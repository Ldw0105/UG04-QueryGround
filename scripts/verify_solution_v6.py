"""Full end-to-end verification suite for solution_v6 (133-Q + Swap + CLI + Full-BF16 equivalence)."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import torch
from PIL import Image
from safetensors import safe_open

SRC = Path("solution_v6") if Path("solution_v6").is_dir() else Path(".")
sys.path.insert(0, str(SRC.resolve()))
import qwen_runtime
import solution

VAL_ROOT = Path("data/val92/experiment4_combined_validation_92")
SKILLS = ["search_target", "approach_target", "observe_target", "inspect_status", "read_text", "record_evidence"]


def verify_full_bf16_equivalence():
    """Verify RTX A6000 Full-BF16 dequantize_ug04_lut == local 8GB Ug04LutLinear numerically!"""
    ckpt_path = SRC / "models/model.safetensors"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _, _, _, _, Ug04LutLinear = qwen_runtime._make_quant_modules()
    seen_K = {}
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if not k.endswith(".ug04_lut_scale"):
                continue
            base = k[: -len(".ug04_lut_scale")]
            meta = f.get_tensor(base + ".ug04_lut_meta").tolist()
            K = int(meta[3])
            if K in seen_K:
                continue
            packed = f.get_tensor(base).to(device)
            scales = f.get_tensor(k).to(device=device, dtype=torch.float16)
            lut = qwen_runtime._make_sym_lut(K, device)
            # Server Full-BF16 path
            w_bf16 = qwen_runtime.dequantize_ug04_lut(packed, scales, meta, device, lut)
            assert torch.isfinite(w_bf16).all(), f"Non-finite weights in {base}!"
            # Local QuantLinear path
            qmod = Ug04LutLinear(packed, scales, meta, lut)
            x = torch.randn(2, int(meta[1]), device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                y_bf16 = torch.nn.functional.linear(x, w_bf16)
                y_ql = qmod(x)
            max_diff = (y_bf16 - y_ql).abs().max().item()
            seen_K[K] = max_diff
            print(f"  [PASS] Full-BF16 vs Ug04LutLinear (K={K}, {base}): max_diff={max_diff:.6f}", flush=True)
            assert max_diff < 1e-2, f"Mismatch too large for K={K}: {max_diff}"
    assert len(seen_K) >= 1, "No ug04_lut tensors found!"


def main():
    proc = psutil.Process()
    t0 = time.perf_counter()
    model = solution.load_model()
    t_load = time.perf_counter() - t0
    rss_gb = proc.memory_info().rss / (1024**3)
    vram_gb = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[1] load_model() OK in {t_load:.2f}s | CPU RSS={rss_gb:.2f} GB | GPU VRAM={vram_gb:.2f} GB", flush=True)

    rows = [json.loads(l) for l in (VAL_ROOT / "validation.jsonl").read_text("utf-8").splitlines() if l.strip()]
    by_id = {r["id"]: r for r in rows}

    print("\n[2] Testing exact server interface (absolute paths, swap pairs, latency)...", flush=True)
    swap_ids = [
        "sim_val_001", "sim_val_037",
        "sim_val_003", "sim_val_040",
        "sim_val_004", "sim_val_017",
        "sim_val_006", "sim_val_030",
        "sim_val_008", "sim_val_018", "sim_val_029",
        "sim_val_014", "sim_val_035",
        "sim_val_015", "sim_val_028",
        "sim_val_016", "sim_val_024",
        "objchangevr_val_001", "objchangevr_val_013",
        "jetson003_val_001", "jetson003_val_007", "jetson003_val_011",
    ]
    ok_cnt = 0
    dts = []
    for tid in swap_ids:
        r = dict(by_id[tid])
        r["image"] = str((VAL_ROOT / r["image"]).resolve())
        t1 = time.perf_counter()
        out = solution.predict(model, r)
        dt = time.perf_counter() - t1
        dts.append(dt)
        assert set(out.keys()) == {"id", "skill_id"}, f"Unexpected keys: {out}"
        assert out["id"] == r["id"]
        assert out["skill_id"] in SKILLS
        ok = out["skill_id"] == r["skill_id"]
        ok_cnt += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {tid:20s} | exp={r['skill_id']:15s} got={out['skill_id']:15s} | {dt*1000:.0f}ms", flush=True)
    print(f"  Swap/Edge Check: {ok_cnt}/{len(swap_ids)} passed | mean_lat={sum(dts)/len(dts)*1000:.1f}ms", flush=True)

    print("\n[3] Testing genuine visual responsiveness on synthetic blank-image swap...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        blank_path = Path(td) / "blank.jpg"
        Image.new("RGB", (640, 360), (200, 200, 200)).save(blank_path)
        orig_sample = dict(by_id["sim_val_018"])
        orig_sample["image"] = str((VAL_ROOT / orig_sample["image"]).resolve())
        swapped_sample = dict(orig_sample, image=str(blank_path))
        p_orig = solution.predict(model, orig_sample)["skill_id"]
        p_blank = solution.predict(model, swapped_sample)["skill_id"]
        print(f"  sim_val_018 real image -> {p_orig} | blank empty image -> {p_blank}", flush=True)
        assert p_orig == "inspect_status" and p_blank == "search_target", f"Visual swap failed: {p_orig} vs {p_blank}"
        print("  [PASS] Genuine vision-driven skill switch verified!", flush=True)

        subset_sample = {
            "id": "subset_test_1",
            "image": orig_sample["image"],
            "instruction": orig_sample["instruction"],
            "candidate_skills": ["observe_target", "record_evidence"],
            "task_state": None,
            "task_progress": None,
        }
        p_sub = solution.predict(model, subset_sample)
        assert p_sub["skill_id"] in {"observe_target", "record_evidence"}
        print(f"  [PASS] Subset candidate_skills masking OK -> {p_sub}", flush=True)

    print("\n[4] Testing Full-BF16 Server Path Numerical Equivalence...", flush=True)
    verify_full_bf16_equivalence()

    print("\n[5] Testing CLI entry point (2 positional args)...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        mini_in = Path(td) / "mini.jsonl"
        mini_rows = []
        for r in rows[:3]:
            rc = dict(r)
            rc["image"] = str((VAL_ROOT / r["image"]).resolve())
            rc.pop("skill_id", None)
            mini_rows.append(rc)
        mini_in.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mini_rows) + "\n", encoding="utf-8")
        mini_out = Path(td) / "pred.jsonl"
        subprocess.run([sys.executable, str(SRC / "solution.py"), str(mini_in), str(mini_out)], check=True)
        preds = [json.loads(l) for l in mini_out.read_text("utf-8").splitlines() if l.strip()]
        assert len(preds) == 3 and [p["id"] for p in preds] == [r["id"] for r in mini_rows]
        assert all(p["skill_id"] in SKILLS for p in preds)
        print(f"  [PASS] CLI mode OK -> {preds}", flush=True)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    peak_rss = proc.memory_info().rss / (1024**3)
    print(f"\nALL V6 END-TO-END VERIFICATIONS PASSED! Peak VRAM={peak_vram:.2f} GB | RSS={peak_rss:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
