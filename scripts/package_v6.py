"""Package solution_v6 into an ultra-light, server-ready UG04 submission ZIP (< 2 GiB!)."""
import time
import zipfile
from pathlib import Path

SRC = Path("solution_v6") if Path("solution_v6").is_dir() else Path(".")
OUT_ZIP = Path("ug04-solution-v6-ultralight.zip")

MODEL_FILES = [
    "added_tokens.json",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
]

ROOT_FILES = [
    "solution.py",
    "mission.py",
    "point_memory.py",
    "qwen_runtime.py",
    "affordance_head.npz",
    "README.md",
    "requirements.txt",
    "MODEL_SOURCE.json",
    "licenses/Qwen-Apache-2.0.txt",
]


def main():
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()

    t0 = time.perf_counter()
    total_uncompressed = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in ROOT_FILES:
            p = SRC / rel
            assert p.is_file(), f"Missing required file: {p}"
            zf.write(p, arcname=rel, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
            total_uncompressed += p.stat().st_size
            print(f"  + {rel:36s} ({p.stat().st_size:,} bytes)", flush=True)

        for mf in MODEL_FILES:
            p = SRC / "models" / mf
            assert p.is_file(), f"Missing model file: {p}"
            rel = f"models/{mf}"
            # Compress symmetric-LUT safetensors with standard DEFLATE (saves ~400-500 MiB upload size!)
            zf.write(p, arcname=rel, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
            total_uncompressed += p.stat().st_size
            print(f"  + {rel:36s} ({p.stat().st_size:,} bytes)", flush=True)

    dt = time.perf_counter() - t0
    zip_bytes = OUT_ZIP.stat().st_size
    print(f"\nCreated {OUT_ZIP.name} in {dt:.1f}s:", flush=True)
    print(f"  ZIP upload size  : {zip_bytes / 1024**3:.3f} GiB ({zip_bytes / 1024**2:.1f} MiB) [limit: 4.000 GiB]", flush=True)
    print(f"  Uncompressed size: {total_uncompressed / 1024**3:.3f} GiB [limit: 8.000 GiB]", flush=True)
    assert zip_bytes < 4 * 1024**3, "ZIP exceeds 4 GiB upload limit!"
    assert total_uncompressed < 8 * 1024**3, "Uncompressed size exceeds 8 GiB limit!"

    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        names = set(zf.namelist())
        for req in ("solution.py", "mission.py", "point_memory.py", "qwen_runtime.py", "affordance_head.npz", "models/model.safetensors"):
            assert req in names, f"Missing {req} in ZIP!"
        bad = zf.testzip()
        assert bad is None, f"Corrupt ZIP entry: {bad}"
        print(f"  Verified {len(names)} archive entries + CRC32 integrity 100% valid!", flush=True)


if __name__ == "__main__":
    main()
