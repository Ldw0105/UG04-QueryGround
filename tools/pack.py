"""Build the offline submission from the checked-out source and weights."""
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "dist" / "UG04-QueryGround.zip"
USAGE = """# UG04 QueryGround

第一视角 RGB 图像与自然语言指令的离线技能选择模型。

安装 requirements.txt 中的依赖，在本目录运行
`python solution.py INPUT.jsonl OUTPUT.jsonl`。
评测平台可直接加载 solution.py 中的 load_model() 和 predict(model, sample)。
图像路径以输入 JSONL 所在目录为基准。每条输出包含 id 和 skill_id。

模型来源、修改说明与授权条款见 THIRD_PARTY.md 和 licenses/。
"""


def package():
    files = [ROOT / n for n in ("solution.py", "requirements.txt", "THIRD_PARTY.md")]
    files.extend((ROOT / "queryground").glob("*.py"))
    for folder in ("weights", "runtime", "licenses"):
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file())
    entries = {p.relative_to(ROOT).as_posix(): p for p in files}
    entries["README.md"] = None
    ARCHIVE.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ARCHIVE.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w") as dest:
            for name, path in sorted(entries.items()):
                entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                content = USAGE.encode("utf-8") if path is None else path.read_bytes()
                dest.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(temporary) as dest:
            if dest.testzip() or set(dest.namelist()) != set(entries):
                raise ValueError("Submission ZIP failed validation.")
        os.replace(temporary, ARCHIVE)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{ARCHIVE} ({ARCHIVE.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    package()
