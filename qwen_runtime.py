"""Ultra-light Adaptive-VRAM Qwen3-VL runtime (V6) with pure-PyTorch NF3/NF4/INT8 + VCD.

Key V6 upgrades over V5:
1. Native pure-PyTorch support for Grouped NF4 (`.ug04_nf4_scale`) and Grouped NF3 (`.ug04_nf3_scale`)
   alongside bnb NF4 and Grouped INT8 — zero external quantization library dependencies.
2. Automatically unpacks to full native BF16 on RTX A6000 (48 GB VRAM) for peak speed, and falls back
   to pure-PyTorch on-the-fly QuantLinear on <= 12 GB GPUs (peak VRAM ~3.0 GB).
3. Visual Contrastive Debiasing (VCD) in binary VQA eliminating small-model yes-bias.
4. Optional zero-overhead in-place LoRA adapter merge support at load time.
"""
from functools import lru_cache
import gc
import io
import json
import math
import os
import re
from pathlib import Path
from string import ascii_uppercase
from unicodedata import normalize

from PIL import Image, ImageOps

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_PATH = Path(__file__).resolve().parent / "models"

_NF4_LEVELS = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)
_NF3_LEVELS = (-1.0, -0.625, -0.345, -0.115, 0.0, 0.185, 0.495, 1.0)


def _unpack_nf4_scales(checkpoint, key, state, *, dtype=None):
    import torch

    scales = checkpoint.get_tensor(key + ".absmax").flatten()
    if "nested_blocksize" in state:
        code = checkpoint.get_tensor(key + ".nested_quant_map")
        nested_scales = checkpoint.get_tensor(key + ".nested_absmax").flatten()
        blocks = torch.arange(scales.numel()) // state["nested_blocksize"]
        scales = code[scales.long()] * nested_scales[blocks] + state["nested_offset"]
    return scales.to(dtype) if dtype is not None else scales


def dequantize_nf4(checkpoint, key, state_key, device):
    import torch

    state = json.loads(bytes(checkpoint.get_tensor(state_key).tolist()))
    packed = checkpoint.get_tensor(key).flatten()
    if packed.dtype != torch.uint8 or state.get("quant_type") != "nf4":
        raise ValueError("unsupported four-bit checkpoint")
    shape, block = state["shape"], state["blocksize"]
    count = shape[0] * shape[1]
    scales = _unpack_nf4_scales(checkpoint, key, state)
    packed = packed.to(device)
    indexes = torch.stack((packed >> 4, packed & 15), dim=-1).flatten()
    codebook = checkpoint.get_tensor(key + ".quant_map").to(device)
    values = codebook[indexes.long()].reshape(-1, block)
    values *= scales.to(device).reshape(-1, 1)
    return values.flatten()[:count].reshape(shape).to(torch.bfloat16)


def dequantize_int8(checkpoint, key, scale_key, device):
    import torch
    from torch.nn.functional import pad

    raw = checkpoint.get_tensor(key)
    scales = checkpoint.get_tensor(scale_key)
    rows, cols = raw.shape
    groups = (cols + 63) // 64
    expanded = raw.to(device=device, dtype=torch.bfloat16)
    if cols % 64:
        expanded = pad(expanded, (0, groups * 64 - cols))
    return (
        expanded.reshape(rows, groups, 64)
        * scales.to(device=device, dtype=torch.bfloat16).unsqueeze(-1)
    ).reshape(rows, -1)[:, :cols].contiguous()


def dequantize_ug04_nf4(packed, scales, shape_meta, device, codebook=None):
    import torch
    from torch.nn.functional import pad

    rows, cols = int(shape_meta[0]), int(shape_meta[1])
    group_size = int(shape_meta[2]) if len(shape_meta) >= 3 else 64
    groups = (cols + group_size - 1) // group_size
    if codebook is None:
        codebook = torch.tensor(_NF4_LEVELS, device=device, dtype=torch.bfloat16)
    p = packed.to(device)
    idx = torch.stack((p >> 4, p & 15), dim=-1).reshape(rows, -1)[:, :cols]
    vals = codebook[idx.long()]
    pad_c = groups * group_size - cols
    if pad_c:
        vals = pad(vals, (0, pad_c))
    out = (vals.reshape(rows, groups, group_size) * scales.to(device=device, dtype=torch.bfloat16).unsqueeze(-1))
    return out.reshape(rows, -1)[:, :cols].contiguous()


def dequantize_ug04_nf3(packed, scales, shape_meta, device, codebook=None):
    import torch
    from torch.nn.functional import pad

    rows, cols = int(shape_meta[0]), int(shape_meta[1])
    group_size = int(shape_meta[2]) if len(shape_meta) >= 3 else 64
    groups = (cols + group_size - 1) // group_size
    if codebook is None:
        codebook = torch.tensor(_NF3_LEVELS, device=device, dtype=torch.bfloat16)
    p = packed.to(device).reshape(rows, -1, 3).to(torch.int32)
    bits24 = p[:, :, 0] | (p[:, :, 1] << 8) | (p[:, :, 2] << 16)
    idx = torch.stack([(bits24 >> (3 * k)) & 7 for k in range(8)], dim=-1).reshape(rows, -1)[:, :cols]
    vals = codebook[idx.long()]
    pad_c = groups * group_size - cols
    if pad_c:
        vals = pad(vals, (0, pad_c))
    out = (vals.reshape(rows, groups, group_size) * scales.to(device=device, dtype=torch.bfloat16).unsqueeze(-1))
    return out.reshape(rows, -1)[:, :cols].contiguous()


def _make_sym_lut(K, device):
    import torch

    base = 2 * K + 1
    table = torch.zeros(256, 2, dtype=torch.bfloat16, device=device)
    codes = torch.arange(base * base, device=device)
    table[: base * base, 0] = ((codes // base) - K).to(torch.bfloat16) / float(K)
    table[: base * base, 1] = ((codes % base) - K).to(torch.bfloat16) / float(K)
    return table


def dequantize_ug04_lut(packed, scales, meta, device, lut=None):
    import torch
    from torch.nn.functional import pad

    rows, cols, group_size, K = int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3])
    groups = (cols + group_size - 1) // group_size
    if lut is None:
        lut = _make_sym_lut(K, device)
    p = packed.to(device=device, dtype=torch.int32)
    vals = lut[p].reshape(rows, -1)[:, :cols]
    pad_c = groups * group_size - cols
    if pad_c:
        vals = pad(vals, (0, pad_c))
    out = vals.reshape(rows, groups, group_size) * scales.to(device=device, dtype=torch.bfloat16).unsqueeze(-1)
    return out.reshape(rows, -1)[:, :cols].contiguous()


def _make_quant_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BnbNF4Linear(nn.Module):
        def __init__(self, packed, scales, codebook, shape, block, bias=None):
            super().__init__()
            self.register_buffer("packed", packed, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.register_buffer("codebook", codebook, persistent=False)
            self.shape = tuple(shape)
            self.block = int(block)
            self.count = self.shape[0] * self.shape[1]
            if bias is not None:
                self.register_buffer("bias", bias, persistent=False)
            else:
                self.bias = None

        def forward(self, x):
            idx = torch.stack((self.packed >> 4, self.packed & 15), dim=-1).flatten()
            w = self.codebook[idx.long()].reshape(-1, self.block) * self.scales.reshape(-1, 1)
            w = w.flatten()[:self.count].reshape(self.shape).to(x.dtype)
            return F.linear(x, w, self.bias)

    class GroupedInt8Linear(nn.Module):
        def __init__(self, raw, scales, bias=None):
            super().__init__()
            self.register_buffer("raw", raw, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.rows, self.cols = raw.shape
            self.groups = (self.cols + 63) // 64
            if bias is not None:
                self.register_buffer("bias", bias, persistent=False)
            else:
                self.bias = None

        def forward(self, x):
            expanded = self.raw.to(x.dtype)
            if self.cols % 64:
                expanded = F.pad(expanded, (0, self.groups * 64 - self.cols))
            w = (expanded.reshape(self.rows, self.groups, 64) * self.scales.to(x.dtype).unsqueeze(-1)).reshape(self.rows, -1)[:, :self.cols]
            return F.linear(x, w, self.bias)

    class Ug04NF4Linear(nn.Module):
        def __init__(self, packed, scales, shape_meta, codebook, bias=None):
            super().__init__()
            self.register_buffer("packed", packed, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.register_buffer("codebook", codebook, persistent=False)
            self.shape_meta = tuple(int(v) for v in shape_meta)
            if bias is not None:
                self.register_buffer("bias", bias, persistent=False)
            else:
                self.bias = None

        def forward(self, x):
            w = dequantize_ug04_nf4(self.packed, self.scales, self.shape_meta, x.device, self.codebook).to(x.dtype)
            return F.linear(x, w, self.bias)

    class Ug04NF3Linear(nn.Module):
        def __init__(self, packed, scales, shape_meta, codebook, bias=None):
            super().__init__()
            self.register_buffer("packed", packed, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.register_buffer("codebook", codebook, persistent=False)
            self.shape_meta = tuple(int(v) for v in shape_meta)
            if bias is not None:
                self.register_buffer("bias", bias, persistent=False)
            else:
                self.bias = None

        def forward(self, x):
            w = dequantize_ug04_nf3(self.packed, self.scales, self.shape_meta, x.device, self.codebook).to(x.dtype)
            return F.linear(x, w, self.bias)

    class Ug04LutLinear(nn.Module):
        def __init__(self, packed, scales, meta, lut, bias=None):
            super().__init__()
            self.register_buffer("packed", packed, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.register_buffer("lut", lut, persistent=False)
            self.rows, self.cols, self.group_size, self.K = (int(v) for v in meta)
            self.groups = (self.cols + self.group_size - 1) // self.group_size
            self.pad_c = self.groups * self.group_size - self.cols
            if bias is not None:
                self.register_buffer("bias", bias, persistent=False)
            else:
                self.bias = None

        def forward(self, x):
            vals = self.lut[self.packed.to(torch.int32)].reshape(self.rows, -1)[:, : self.cols]
            if self.pad_c:
                vals = F.pad(vals, (0, self.pad_c))
            w = (
                vals.reshape(self.rows, self.groups, self.group_size)
                * self.scales.to(x.dtype).unsqueeze(-1)
            ).reshape(self.rows, -1)[:, : self.cols]
            return F.linear(x, w.to(x.dtype), self.bias)

    return BnbNF4Linear, GroupedInt8Linear, Ug04NF4Linear, Ug04NF3Linear, Ug04LutLinear


@lru_cache(maxsize=2)
def load(model_dir=None, lora_path=None):
    import torch
    import torch.nn as nn
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    path = Path(model_dir) if model_dir is not None else MODEL_PATH
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if hasattr(config, "quantization_config"):
        del config.quantization_config

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_file = path / "model.safetensors"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device.type == "cuda" else 0.0
    # Estimate dequantized BF16 footprint from config (hidden_size=2560 -> 4B ~8.8 GB; hidden_size=2048 -> 2B ~4.1 GB)
    hidden_sz = getattr(getattr(config, "text_config", config), "hidden_size", 2048)
    est_bf16_gb = 9.0 if hidden_sz >= 2500 else 4.3
    # Full BF16 when VRAM easily fits (e.g., RTX A6000 48 GB for 4B, or 8 GB GPU for 2B)
    use_quant_linear = (device.type == "cuda") and (vram_gb < est_bf16_gb + 2.0)
    if device.type == "cpu":
        torch.set_num_threads(4)

    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)

    BnbNF4Linear, GroupedInt8Linear, Ug04NF4Linear, Ug04NF3Linear, Ug04LutLinear = _make_quant_modules()
    linear_parents = {}
    if use_quant_linear:
        for mod_name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                linear_parents[mod_name + ".weight"] = mod_name

    nf4_cb = torch.tensor(_NF4_LEVELS, device=device, dtype=torch.bfloat16)
    nf3_cb = torch.tensor(_NF3_LEVELS, device=device, dtype=torch.bfloat16)
    lut_cache = {}

    def get_lut(K_val):
        if K_val not in lut_cache:
            lut_cache[K_val] = _make_sym_lut(K_val, device)
        return lut_cache[K_val]

    with safe_open(ckpt_file, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        parameters = {}
        replaced = {}
        for key in list(model.state_dict().keys()):
            if key not in keys:
                continue
            bnb_key = key + ".quant_state.bitsandbytes__nf4"
            i8_key = key + ".ug04_scale"
            nf4_key = key + ".ug04_nf4_scale"
            nf3_key = key + ".ug04_nf3_scale"
            lut_key = key + ".ug04_lut_scale"
            is_quant = (bnb_key in keys) or (i8_key in keys) or (nf4_key in keys) or (nf3_key in keys) or (lut_key in keys)

            if use_quant_linear and key in linear_parents and is_quant:
                mod_name = linear_parents[key]
                bias_key = mod_name + ".bias"
                bias = (
                    checkpoint.get_tensor(bias_key).to(device=device, dtype=torch.bfloat16)
                    if bias_key in keys
                    else None
                )
                if lut_key in keys:
                    packed = checkpoint.get_tensor(key).to(device)
                    scales = checkpoint.get_tensor(lut_key).to(device=device, dtype=torch.float16)
                    meta = checkpoint.get_tensor(key + ".ug04_lut_meta").tolist()
                    replaced[mod_name] = Ug04LutLinear(packed, scales, meta, get_lut(int(meta[3])), bias=bias)
                elif bnb_key in keys:
                    state = json.loads(bytes(checkpoint.get_tensor(bnb_key).tolist()))
                    packed = checkpoint.get_tensor(key).flatten().to(device)
                    scales = _unpack_nf4_scales(checkpoint, key, state, dtype=torch.bfloat16).to(device)
                    codebook = checkpoint.get_tensor(key + ".quant_map").to(device=device, dtype=torch.bfloat16)
                    replaced[mod_name] = BnbNF4Linear(packed, scales, codebook, state["shape"], state["blocksize"], bias=bias)
                elif nf3_key in keys:
                    packed = checkpoint.get_tensor(key).to(device)
                    scales = checkpoint.get_tensor(nf3_key).to(device=device, dtype=torch.float16)
                    shp = checkpoint.get_tensor(key + ".ug04_nf3_shape").tolist()
                    replaced[mod_name] = Ug04NF3Linear(packed, scales, shp, nf3_cb, bias=bias)
                elif nf4_key in keys:
                    packed = checkpoint.get_tensor(key).to(device)
                    scales = checkpoint.get_tensor(nf4_key).to(device=device, dtype=torch.float16)
                    shp = checkpoint.get_tensor(key + ".ug04_nf4_shape").tolist()
                    replaced[mod_name] = Ug04NF4Linear(packed, scales, shp, nf4_cb, bias=bias)
                else:
                    raw = checkpoint.get_tensor(key).to(device)
                    scales = checkpoint.get_tensor(i8_key).to(device=device, dtype=torch.float16)
                    replaced[mod_name] = GroupedInt8Linear(raw, scales, bias=bias)
                continue

            if lut_key in keys:
                meta = checkpoint.get_tensor(key + ".ug04_lut_meta").tolist()
                value = dequantize_ug04_lut(
                    checkpoint.get_tensor(key),
                    checkpoint.get_tensor(lut_key),
                    meta,
                    device,
                    get_lut(int(meta[3])),
                )
            elif bnb_key in keys:
                value = dequantize_nf4(checkpoint, key, bnb_key, device)
            elif nf3_key in keys:
                value = dequantize_ug04_nf3(
                    checkpoint.get_tensor(key),
                    checkpoint.get_tensor(nf3_key),
                    checkpoint.get_tensor(key + ".ug04_nf3_shape").tolist(),
                    device,
                    nf3_cb,
                )
            elif nf4_key in keys:
                value = dequantize_ug04_nf4(
                    checkpoint.get_tensor(key),
                    checkpoint.get_tensor(nf4_key),
                    checkpoint.get_tensor(key + ".ug04_nf4_shape").tolist(),
                    device,
                    nf4_cb,
                )
            elif i8_key in keys:
                value = dequantize_int8(checkpoint, key, i8_key, device)
            else:
                t = checkpoint.get_tensor(key)
                value = t.to(device=device, dtype=torch.bfloat16 if t.is_floating_point() else None)
            parameters[key] = value

    for mod_name, qmod in replaced.items():
        parts = mod_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], qmod)
        parameters.pop(mod_name + ".bias", None)

    missing, unexpected = model.load_state_dict(parameters, assign=True, strict=False)
    del parameters, replaced
    gc.collect()
    if set(missing) - {"lm_head.weight"} or unexpected:
        raise ValueError(f"Qwen weight mismatch: {missing}, {unexpected}")
    model.tie_weights()

    # Optional zero-overhead in-place LoRA merge
    if lora_path is not None and Path(lora_path).is_file():
        with safe_open(str(lora_path), framework="pt", device="cpu") as lf:
            lkeys = set(lf.keys())
            meta = lf.metadata() or {}
            scale = float(meta.get("lora_scale", 2.0))
            bases = sorted({k[:-7] for k in lkeys if k.endswith(".lora_A")})
            for bname in bases:
                A = lf.get_tensor(bname + ".lora_A").to(device=device, dtype=torch.float32)
                B = lf.get_tensor(bname + ".lora_B").to(device=device, dtype=torch.float32)
                parts = bname.split(".")
                mod = model
                for p in parts:
                    mod = getattr(mod, p)
                if hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                    mod.weight.data.add_((B @ A * scale).to(mod.weight.dtype))

    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return model, processor, device


def prepare_image(image, max_side=768, cyan_border=False):
    if image is None:
        return None
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as source:
            if getattr(source, "format", None) == "JPEG":
                try:
                    source.draft("RGB", (max_side, max_side))
                except Exception:
                    pass
            rgb = source.convert("RGB")
    elif isinstance(image, (str, Path)):
        with Image.open(image) as source:
            if getattr(source, "format", None) == "JPEG":
                try:
                    source.draft("RGB", (max_side, max_side))
                except Exception:
                    pass
            rgb = source.convert("RGB")
    else:
        rgb = image.convert("RGB").copy()
    rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    if cyan_border:
        border = max(4, min(rgb.size) // 80)
        rgb = ImageOps.expand(rgb, border=border, fill=(0, 255, 255))
    return rgb


_MOTION_NUMBER = (
    r"(?:[0-9]+(?:\.[0-9]+)?|"
    r"[零〇一二两三四五六七八九]?十[一二三四五六七八九]?|"
    r"[零〇一二两三四五六七八九](?:点[零〇一二两三四五六七八九]+)?|半)"
)
_TURN = re.compile(
    rf"(?:(?:向|往)?(?P<direction>[左右])(?:边|侧)?\s*(?:转(?:向|动)?|偏转)|(?P<clock>顺时针|逆时针)\s*(?:转(?:向|动)?|旋转)?)\s*(?P<angle>{_MOTION_NUMBER})\s*(?:度|°)"
)
_FORWARD = re.compile(
    rf"(?:前进|前移|(?:向|往)前(?:走|移动|挪|开|行驶)?)\s*(?P<distance>{_MOTION_NUMBER})\s*(?P<unit>厘米|公分|cm|米|m)(?![a-zA-Z])",
    flags=re.IGNORECASE,
)
_TURN_EN = re.compile(
    rf"\bturn\s+(?P<direction>left|right)\s+(?:by\s+)?(?P<angle>{_MOTION_NUMBER})\s*(?:degrees?\b|°)",
    re.IGNORECASE,
)
_FORWARD_EN = re.compile(
    rf"\b(?:go|move|drive)\s+forward\s+(?P<distance>{_MOTION_NUMBER})\s*"
    r"(?P<unit>cm|centimet(?:er|re)s?|m|met(?:er|re)s?)\b",
    re.IGNORECASE,
)
_DIGITS = dict(zip("零一二三四五六七八九", range(10)), 〇=0, 两=2)


def motion_number(text):
    if text == "半":
        return 0.5
    if text[0].isascii():
        return float(text)
    if "点" in text:
        left, right = text.split("点", 1)
        whole = motion_number(left) if left else 0.0
        frac = float("0." + "".join(str(_DIGITS[c]) for c in right if c in _DIGITS))
        return whole + frac
    if "十" not in text:
        return float(_DIGITS[text])
    tens, ones = text.split("十")
    return float(10 * (_DIGITS[tens] if tens else 1) + (_DIGITS[ones] if ones else 0))


def explicit_observation(instruction):
    instruction = normalize("NFKC", instruction)
    turns = [*list(_TURN.finditer(instruction)), *list(_TURN_EN.finditer(instruction))]
    advances = [*list(_FORWARD.finditer(instruction)), *list(_FORWARD_EN.finditer(instruction))]
    if len(turns) > 1 or len(advances) > 1:
        return {}
    args = {}
    if turns:
        turn = turns[0]
        direction = turn.groupdict().get("direction")
        clock = turn.groupdict().get("clock")
        is_right = (direction and direction.casefold() in ("右", "right")) or (clock == "顺时针")
        val = motion_number(turn["angle"]) * (-1.0 if is_right else 1.0)
        val = max(-20.0, min(20.0, val))
        if abs(val - round(val)) < 1e-6:
            val = int(round(val))
        args["turn_deg"] = val
    if advances:
        forward = advances[0]
        unit = forward["unit"].casefold()
        dist = motion_number(forward["distance"]) / (1.0 if unit in ("米", "m", "meter", "meters", "metre", "metres") else 100.0)
        args["distance_m"] = round(max(0.0, min(0.15, dist)), 4)
    return args


def checked_motion(args):
    if not isinstance(args, dict) or not args:
        raise ValueError("调整观察没有生成有效参数")
    filtered = {k: args[k] for k in ("turn_deg", "distance_m") if k in args and args[k] is not None}
    if not filtered:
        raise ValueError("调整观察缺少有效字段")
    angle = filtered.get("turn_deg", 0)
    distance = filtered.get("distance_m", 0)
    if (
        type(angle) not in (int, float)
        or type(distance) not in (int, float)
        or not math.isfinite(angle)
        or not math.isfinite(distance)
    ):
        raise ValueError("调整观察参数非有限数值")
    angle = max(-20.0, min(20.0, float(angle)))
    distance = max(0.0, min(0.15, float(distance)))
    clean = {}
    if abs(angle) >= 0.5:
        clean["turn_deg"] = int(round(angle)) if abs(angle - round(angle)) < 1e-3 else round(angle, 2)
    if distance >= 0.005:
        clean["distance_m"] = round(distance, 3)
    if not clean:
        raise ValueError("调整观察动作量为零")
    return clean


def motion_payload(args):
    try:
        return checked_motion(args)
    except ValueError:
        return {}


def _extract_json_obj(raw):
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    text = fenced.group(1) if fenced else raw
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def score_binary_vqa(raw_image, question, *, max_side=768, system=None):
    """Calibrated binary visual QA with Visual Contrastive Debiasing (VCD) + dual-order check."""
    import torch

    model, processor, device = load()
    frame = prepare_image(raw_image, max_side=max_side, cyan_border=False)
    yes_id = processor.tokenizer.encode("是", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("否", add_special_tokens=False)[0]
    a_id = processor.tokenizer.encode("A", add_special_tokens=False)[0]
    b_id = processor.tokenizer.encode("B", add_special_tokens=False)[0]

    def run_logits(img_obj, prompt_text, ids):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
        content = [{"type": "image", "image": img_obj}] if img_obj is not None else []
        content.append({"type": "text", "text": prompt_text})
        msgs.append({"role": "user", "content": content})
        chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(
            text=[chat],
            images=[img_obj] if img_obj is not None else None,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            logits = model(**inp, logits_to_keep=1, use_cache=False).logits[0, -1]
        return logits[ids].float()

    p1 = question + " 请严格依据画面客观判断，不要猜测，只回答“是”或“否”。"
    l1 = run_logits(frame, p1, [yes_id, no_id])
    margin = (l1[0] - l1[1]).item()

    if abs(margin) < 2.2:
        # Order-swapped debiasing + Visual Contrastive Debiasing (subtracting text-only prior bias)
        l_ab = run_logits(frame, question + "\n请严格依据画面选择：\nA. 是\nB. 否\n只输出一个字母：", [a_id, b_id])
        l_ba = run_logits(frame, question + "\n请严格依据画面选择：\nA. 否\nB. 是\n只输出一个字母：", [a_id, b_id])
        pair_margin = 0.5 * ((l_ab[0] - l_ab[1]).item() + (l_ba[1] - l_ba[0]).item())
        l_null = run_logits(None, p1, [yes_id, no_id])
        null_prior = (l_null[0] - l_null[1]).item()
        margin = 0.40 * (margin - 0.35 * max(0.0, null_prior)) + 0.60 * pair_margin

    return ("yes" if margin >= 0.0 else "no"), margin


def answer_open_vqa(raw_image, question, *, max_side=768):
    import torch

    model, processor, device = load()
    frame = prepare_image(raw_image, max_side=max_side, cyan_border=False)
    prompt = question + " 只根据这张历史照片客观回答，使用简短中文，颜色问题只回答物体主体颜色，看不清回答无法判断。"
    msgs = [{"role": "user", "content": [{"type": "image", "image": frame}, {"type": "text", "text": prompt}]}]
    chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[chat], images=[frame], return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=36, do_sample=False)
    return processor.tokenizer.decode(out[0][inp.input_ids.shape[-1]:], skip_special_tokens=True).strip()


def compare_saved_views(candidates, instruction, *, max_side=576):
    import torch

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    model, processor, device = load()
    frames = [prepare_image(c["image"], max_side=max_side, cyan_border=False) for c in candidates]

    single_query = (
        "只判断物体视觉外观与周边特征，忽略移动要求。"
        f"这张照片中的目标是否符合下列指令描述的外观特征？指令：「{instruction}」"
    )
    single_scores = [score_binary_vqa(frame, single_query, max_side=max_side)[1] for frame in frames]

    pair_scores = [0.0] * len(candidates)
    if len(candidates) == 2:
        a_id = processor.tokenizer.encode("A", add_special_tokens=False)[0]
        b_id = processor.tokenizer.encode("B", add_special_tokens=False)[0]

        def compare_pair(img_a, img_b):
            content = [
                {"type": "text", "text": "图A："},
                {"type": "image", "image": img_a},
                {"type": "text", "text": "图B："},
                {"type": "image", "image": img_b},
                {
                    "type": "text",
                    "text": (
                        f"忽略移动动作，仅对比图A与图B中物体的视觉外观特征（如颜色、标牌、物体类型）。"
                        f"哪一张图中的目标更符合指令「{instruction}」的描述？请只输出 A 或 B："
                    ),
                },
            ]
            chat = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            inp = processor(text=[chat], images=[img_a, img_b], return_tensors="pt").to(device)
            with torch.inference_mode():
                logits = model(**inp, logits_to_keep=1, use_cache=False).logits[0, -1]
            return (logits[a_id] - logits[b_id]).float().item()

        m_ab = compare_pair(frames[0], frames[1])
        m_ba = compare_pair(frames[1], frames[0])
        sym_margin = 0.5 * (m_ab - m_ba)
        pair_scores = [sym_margin, -sym_margin]
    elif 3 <= len(candidates) <= 6:
        letters = list(ascii_uppercase[: len(candidates)])
        l_ids = [processor.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in letters]

        def score_multi(order_idx):
            content = []
            ordered_imgs = []
            for pos, orig_i in enumerate(order_idx):
                content.append({"type": "text", "text": f"图{letters[pos]}："})
                content.append({"type": "image", "image": frames[orig_i]})
                ordered_imgs.append(frames[orig_i])
            content.append({
                "type": "text",
                "text": f"忽略移动要求，仅根据视觉外观特征选择最符合指令「{instruction}」的一张图。只输出一个字母（{'/'.join(letters)}）：",
            })
            chat = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            inp = processor(text=[chat], images=ordered_imgs, return_tensors="pt").to(device)
            with torch.inference_mode():
                logits = model(**inp, logits_to_keep=1, use_cache=False).logits[0, -1]
            lp = logits[l_ids].float().log_softmax(dim=0).tolist()
            return {orig_i: lp[pos] for pos, orig_i in enumerate(order_idx)}

        fwd = score_multi(list(range(len(candidates))))
        rev = score_multi(list(reversed(range(len(candidates)))))
        pair_scores = [0.5 * (fwd[i] + rev[i]) for i in range(len(candidates))]

    fused = [0.60 * pair_scores[i] + 0.40 * single_scores[i] for i in range(len(candidates))]
    best_idx = max(range(len(candidates)), key=lambda i: fused[i])
    return candidates[best_idx]


def decide(image, system, data, candidates, targets, *, include_parameters=False, workshop=False):
    import torch

    model, processor, device = load()
    frame_rgb = prepare_image(image, max_side=512, cyan_border=False)
    options = []
    inputs = json.loads(data)
    for skill in candidates:
        if skill == "approach_target" and targets:
            options.extend((skill, label) for label in targets)
        options.append((skill, ""))
    choices = dict(zip(ascii_uppercase, options, strict=False))
    descriptions = inputs["candidates"]
    rows = []
    for code, (skill, label) in choices.items():
        detail = ""
        if label:
            item = inputs["saved_targets"][label]
            pt = item["point"]
            loc_str = f"第{pt}站（{pt}号点）" if workshop else {2: "第1站/2号点", 5: "第2站/5号点", 7: "第3站/7号点"}.get(pt, f"{pt}号点")
            detail = f"到{item['name']}（引用{loc_str}的已存定位）"
        elif skill == "approach_target" and targets:
            detail = "尚未找到匹配的定位时请求接近"
        rows.append(f"{code}. {detail or descriptions[skill]}")
    options_text = "\n".join(rows)
    current_request = inputs.get("current_request", inputs["instruction"])
    history = ""
    if inputs.get("saved_steps") and "previous_skill" not in inputs:
        history = "已完成的步骤及真实反馈：" + json.dumps(inputs["saved_steps"][-6:], ensure_ascii=False) + "\n"
    question = (
        f"{history}当前要求：{current_request}\n"
        "选择当前要执行的下一步。若要求靠近且已有精确匹配的定位，优先选相应引用项。"
        "存在已存定位本身不代表用户要求移动。\n"
        f"{options_text}\n请只输出一个字母。"
    )
    tokens = [processor.tokenizer.encode(code, add_special_tokens=False) for code in choices]
    if any(len(token) != 1 for token in tokens):
        raise ValueError("invalid Qwen option tokens")
    token_ids = [token[0] for token in tokens]

    def encode(frame, text):
        content = [{"type": "image", "image": frame}] if frame is not None else []
        content.append({"type": "text", "text": text})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return processor(
            text=[prompt],
            images=[frame] if frame is not None else None,
            return_tensors="pt",
        ).to(device)

    def score(frame, text=question, ids=token_ids):
        logits = model(**encode(frame, text), logits_to_keep=1, use_cache=False).logits[0, -1]
        return logits[ids].float().log_softmax(dim=0)

    with torch.inference_mode():
        scores = score(None)
        best = scores.topk(min(2, len(options))).values
        if frame_rgb is not None:
            image_weight = 0.45 if len(best) == 2 and (best[0] - best[1]).item() < 1.2 else 0.25
            scores = (1.0 - image_weight) * scores + image_weight * score(frame_rgb)
        position = scores.argmax().item()
        skill, label = options[position]

        if (
            "previous_skill" not in inputs
            and skill in ("search_target", "approach_target")
            and "search_target" in candidates
            and "approach_target" in candidates
            and (targets or (len(best) == 2 and (best[0] - best[1]).item() < 1.2))
        ):
            distinction = (
                "判断下面一句话当前要求执行的动作。"
                "例如『请找到图书馆的位置，稍后还要回来』当前只要求定位，『把机器人开去教室』『回到刚才的地点』当前要求移动。"
                f"现在的指令是：{inputs['instruction']}\n"
            )
            move = "当前立即移动至目标附近，或返回先前地点"
            locate = "当前只获取或确认目标的位置坐标"
            first = score(None, f"{distinction}A. {move}\nB. {locate}\n选项：", token_ids[:2])
            second = score(None, f"{distinction}A. {locate}\nB. {move}\n选项：", token_ids[:2])
            travel_margin = ((first[0] - first[1] + second[1] - second[0]) / 2.0).item()
            yes_no = [processor.tokenizer.encode(value, add_special_tokens=False) for value in ("是", "否")]
            if all(len(ids) == 1 for ids in yes_no):
                binary = score(
                    None,
                    "判断一句机器人指令当前是否要求小车立即实际行驶。"
                    "「带车到展台边」「驶去校门口」「返回先前地点」「回到第一站的位置」要求立即行驶，答案是。"
                    "「给出校门的坐标」「找到图书馆的位置，稍后还要回来」当前只需定位不移动，答案否。"
                    f"指令：{inputs['instruction']}\n当前要求小车立即行驶吗？只回答是或否。答案：",
                    [ids[0] for ids in yes_no],
                )
                travel_margin = 0.35 * travel_margin + 0.65 * (binary[0] - binary[1]).item()
            if travel_margin < -0.15:
                skill, label = "search_target", ""
            elif travel_margin > 0.15:
                approaches = [i for i, (name, _) in enumerate(options) if name == "approach_target"]
                skill, label = options[max(approaches, key=lambda i: scores[i].item())]

    if skill == "approach_target":
        request = inputs["instruction"].casefold()
        named = [
            ref for ref, item in inputs["saved_targets"].items()
            if item["name"] and item["name"].casefold() in request
        ]
        if len(named) == 1:
            label = named[0]
        elif not label:
            m_st = re.search(r"第([一二12])(?:个)?(?:站|任务点|点位)|([25二五])号点", inputs["instruction"])
            if m_st:
                st_idx = 1 if (m_st.group(1) in ("一", "1") or m_st.group(2) in ("2", "二")) else 2
                target_pt = st_idx if workshop else {1: 2, 2: 5}[st_idx]
                pt_refs = [ref for ref, item in inputs["saved_targets"].items() if item["point"] == target_pt]
                if pt_refs:
                    label = pt_refs[-1]
            elif len(inputs["saved_targets"]) == 1:
                label = next(iter(inputs["saved_targets"]))

    description = inputs["saved_targets"][label]["name"] if label else inputs["instruction"]
    result = dict(skill_id=skill, target_ref=label, target_description=description, scene="当前画面")
    explicit = explicit_observation(inputs["instruction"]) if skill == "observe_target" else {}
    if include_parameters and explicit:
        result["observe_args"] = motion_payload(explicit)
        return result

    if include_parameters and skill in ("search_target", "observe_target"):
        if skill == "search_target":
            prompt = (
                f"指令：「{inputs['instruction']}」。仅提取要定位的目标名称，保留原词和专名。"
                '只输出一个 JSON 对象，例如 {"target_name":"实验小学"}。'
                "去掉请、找到、确认、在地图上的位置、稍后回来等任务描述，不要添加指令中未出现的名字。"
            )
            gen_frame = None
        else:
            gen_frame = prepare_image(image, max_side=640, cyan_border=True)
            prompt = (
                f"指令：「{inputs['instruction']}」。图像四周有青色细边框标出画面边界。"
                "技能已选定为调整观测，请先观察目标物体在画面的哪一侧被青色边界截断（left/right/top/bottom/both/none），"
                "再决定小车转角 turn_deg 和前进距离 distance_m。\n"
                "重要方向规则：\n"
                "- 若目标在左侧被青色边界截断，需向左转，turn_deg 必须为正数（如 +8 到 +15）。\n"
                "- 若目标在右侧被青色边界截断，需向右转，turn_deg 必须为负数（如 -8 到 -15）。\n"
                "- turn_deg 范围 [-20, 20]，distance_m 范围 [0, 0.15]，至少一项非零。\n"
                '只输出一个 JSON 对象，例如 {"clipped_side":"right","turn_deg":-10,"distance_m":0}。'
            )
        encoded = encode(gen_frame, prompt)
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=72, do_sample=False)
        raw = processor.tokenizer.decode(output[0][encoded.input_ids.shape[-1]:], skip_special_tokens=True).strip()
        fields = _extract_json_obj(raw)
        if skill == "search_target" and isinstance(fields, dict) and isinstance(fields.get("target_name"), str):
            name = fields["target_name"].strip()
            if 0 < len(name) <= 80 and name.casefold() in inputs["instruction"].casefold():
                result["target_name"] = name
        if skill == "observe_target":
            inst_txt = inputs["instruction"]
            if not isinstance(fields, dict):
                fields = {}
            side = str(fields.get("clipped_side", "")).lower().strip()
            angle = fields.get("turn_deg", 0)
            dist = fields.get("distance_m", 0)
            if type(angle) not in (int, float) or not math.isfinite(angle):
                angle = 0.0
            if type(dist) not in (int, float) or not math.isfinite(dist):
                dist = 0.0
            want_left = side == "left" or (side in ("", "none") and bool(re.search(r"左侧|左边", inst_txt)) and not re.search(r"右侧|右边", inst_txt))
            want_right = side == "right" or (side in ("", "none") and bool(re.search(r"右侧|右边", inst_txt)) and not re.search(r"左侧|左边", inst_txt))
            if want_left:
                angle = abs(angle) if abs(angle) >= 2.0 else 10.0
            elif want_right:
                angle = -abs(angle) if abs(angle) >= 2.0 else -10.0
            elif abs(angle) < 0.5 and dist < 0.005:
                angle = -8.0 if re.search(r"右", inst_txt) else 8.0
            result["observe_args"] = motion_payload({"turn_deg": angle, "distance_m": dist})
    return result
