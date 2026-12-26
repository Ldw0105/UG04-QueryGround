"""Fast multi-threaded downloader for unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit from ModelScope."""
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

REPO = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
OUT_DIR = Path("models_4b_raw")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHUNK = 16 * 1024 * 1024  # 16 MB chunks


def list_files():
    url = f"https://modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Recursive=True"
    data = json.loads(urllib.request.urlopen(url, timeout=20).read().decode("utf-8"))
    files = []
    for item in data["Data"]["Files"]:
        if item["Type"] == "blob":
            name = item["Path"]
            if name.endswith((".safetensors", ".json", ".txt", ".jinja", ".md")):
                files.append((name, item["Size"]))
    return files


def download_small(name):
    target = OUT_DIR / name
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://modelscope.cn/models/{REPO}/resolve/master/{name}"
    data = urllib.request.urlopen(url, timeout=30).read()
    target.write_bytes(data)
    print(f"Downloaded {name} ({len(data)} bytes)", flush=True)


def download_large(name, size):
    target = OUT_DIR / name
    if target.exists() and target.stat().st_size == size:
        print(f"Already downloaded: {name} ({size} bytes)", flush=True)
        return
    parts_dir = OUT_DIR / (name + ".chunks")
    parts_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://modelscope.cn/models/{REPO}/resolve/master/{name}"
    starts = list(range(0, size, CHUNK))

    def fetch(start):
        stop = min(start + CHUNK, size) - 1
        expected = stop - start + 1
        part = parts_dir / f"{start:012d}"
        if part.exists() and part.stat().st_size == expected:
            return
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop}"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    buf = bytearray()
                    while len(buf) < expected:
                        block = resp.read(1024 * 1024)
                        if not block:
                            break
                        buf.extend(block)
                if len(buf) != expected:
                    raise IOError(f"Short read {len(buf)} != {expected}")
                part.write_bytes(buf)
                return
            except Exception as e:
                if attempt == 5:
                    raise
                time.sleep(1.5 * (attempt + 1))

    t0 = time.perf_counter()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(fetch, s) for s in starts]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            done += 1
            if done % 25 == 0 or done == len(starts):
                mb = min(done * CHUNK, size) / 1024**2
                speed = mb / max(time.perf_counter() - t0, 1e-3)
                print(f"{name}: {done}/{len(starts)} chunks ({mb:.0f}/{size/1024**2:.0f} MB, {speed:.1f} MB/s)", flush=True)

    tmp = target.with_suffix(".part")
    with tmp.open("wb") as out:
        for s in starts:
            p = parts_dir / f"{s:012d}"
            out.write(p.read_bytes())
    assert tmp.stat().st_size == size, f"Size mismatch {tmp.stat().st_size} != {size}"
    tmp.replace(target)
    for s in starts:
        (parts_dir / f"{s:012d}").unlink()
    parts_dir.rmdir()
    print(f"Verified complete: {name} ({size/1024**3:.3f} GB)", flush=True)


def main():
    files = list_files()
    print(f"Found {len(files)} files in {REPO}", flush=True)
    for name, size in files:
        if size > 50 * 1024 * 1024:
            download_large(name, size)
        else:
            download_small(name)
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
