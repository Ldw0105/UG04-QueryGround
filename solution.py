"""Select one candidate skill for each RGB frame and task instruction."""
import argparse
import json
import sys
from pathlib import Path

# Course runners may load this file by path from another working directory.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from queryground.model import diagnostics, load_model, predict

__all__ = ["load_model", "predict", "diagnostics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input samples in JSONL format")
    parser.add_argument("output", type=Path, help="Output predictions in JSONL format")
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if source == output:
        parser.error("Choose a separate path for predictions.")
    output.parent.mkdir(parents=True, exist_ok=True)
    model = load_model()
    with source.open(encoding="utf-8-sig") as samples, output.open("w", encoding="utf-8") as predictions:
        for line in samples:
            if line.strip():
                sample = json.loads(line)
                sample["image"] = str((source.parent / sample["image"]).resolve())
                result = predict(model, sample)
                predictions.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
