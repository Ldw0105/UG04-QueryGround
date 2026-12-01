"""Run per-question evaluation with unlabelled model inputs and the published score."""

import argparse
import solution
import json
import platform
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

from queryground.task import SKILLS


INPUT_FIELDS = ('id', 'image', 'instruction', 'candidate_skills', 'task_state', 'task_progress')
MIB = 1024 * 1024


def rows_from(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Expected a nonempty JSONL file with unique ids.')
    return rows


def model_input(row, data_path):
    sample = {name: row[name] for name in INPUT_FIELDS if name in row}
    sample['image'] = str((Path(data_path).resolve().parent / sample['image']).resolve())
    return sample


def is_valid(output, sample):
    return (isinstance(output, dict) and output.get('id') == sample['id']
            and output.get('skill_id') in SKILLS)


def evaluate_records(records):
    pairs = [(record['expected'], record.get('predicted')) for record in records]
    n = len(pairs)
    counts = Counter(pairs)
    correct = sum(counts[skill, skill] for skill in SKILLS)
    f1 = {}
    for skill in SKILLS:
        tp = counts[skill, skill]
        denominator = sum(count for (y, p), count in counts.items() if y == skill)
        denominator += sum(count for (y, p), count in counts.items() if p == skill)
        f1[skill] = 2 * tp / denominator if denominator else 0.0
    valid = [r for r in records if r.get('predicted') in SKILLS]
    latency = [r['latency_ms'] for r in valid]
    time_points = 40 * sum(max(0.0, 1.0 - ms / 1500.0) for ms in latency) / n
    macro = statistics.mean(f1.values())
    return {
        'n': n, 'correct': correct, 'valid': len(valid), 'accuracy': correct / n,
        'macro_f1': macro, 'skill_f1': f1,
        'confusion_columns': [*SKILLS, 'invalid'],
        'confusion_matrix': [[counts[y, p] for p in (*SKILLS, None)] for y in SKILLS],
        'mean_latency_ms': statistics.mean(latency) if latency else None,
        'median_latency_ms': statistics.median(latency) if latency else None,
        'p90_latency_ms': float(np.percentile(latency, 90)) if latency else None,
        'max_latency_ms': max(latency) if latency else None,
        'under_1500_ms': sum(ms < 1500 for ms in latency),
        'latency_points': time_points,
        'score': 35 * correct / n + 25 * macro + time_points,
    }


class MemoryMonitor:
    def __init__(self):
        self.process = psutil.Process()
        self.peak_rss = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.observe, daemon=True)

    def measure(self):
        rss = 0
        for process in [self.process, *self.process.children(recursive=True)]:
            try:
                rss += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self.peak_rss = max(self.peak_rss, rss)

    def observe(self):
        while not self.stop.wait(0.02):
            self.measure()

    def __enter__(self):
        self.measure()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.measure()


def benchmark(module, input_path, destination, limit=None, warmup=1):
    rows = rows_from(input_path)[:limit]
    prepared = [model_input(row, input_path) for row in rows]
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    torch_version = None
    peak_cuda_mib = None
    device = None
    cpu_start = time.process_time()
    started = time.perf_counter()
    with MemoryMonitor() as memory:
        model = module.load_model()
        load_seconds = time.perf_counter() - started
        torch = sys.modules.get('torch')
        if torch is not None:
            torch_version = torch.__version__
            if torch.cuda.is_initialized():
                device = torch.cuda.get_device_name()
        try:
            for sample in prepared[:warmup]:
                module.predict(model, sample)
            with (destination / 'records.jsonl').open('w', encoding='utf-8') as output:
                for i, (truth, sample) in enumerate(zip(rows, prepared), 1):
                    start = time.perf_counter()
                    prediction, detail = module.predict(model, sample), {}
                    elapsed = (time.perf_counter() - start) * 1000
                    if hasattr(module, 'diagnostics'):
                        detail = module.diagnostics(model)
                    record = {
                        'id': sample['id'], 'expected': truth['skill_id'],
                        'predicted': prediction['skill_id'] if is_valid(prediction, sample) else None,
                        'latency_ms': elapsed, 'source': truth.get('source'), 'detail': detail,
                    }
                    records.append(record)
                    output.write(json.dumps(record, ensure_ascii=False) + '\n')
                    output.flush()
                    if i in (1, len(rows)) or i % 10 == 0:
                        print(f'{i}/{len(rows)} {record["id"]} {record["predicted"]} {elapsed:.1f} ms', flush=True)
            if device:
                peak_cuda_mib = torch.cuda.max_memory_allocated() / MIB
        finally:
            if hasattr(module, 'close_model'):
                module.close_model(model)
    result = evaluate_records(records)
    result.update({
        'warmup': min(warmup, len(rows)),
        'cold_load_seconds': load_seconds,
        'peak_process_tree_rss_mib': memory.peak_rss / MIB,
        'peak_torch_cuda_allocated_mib': peak_cuda_mib,
        'wall_seconds_with_load': time.perf_counter() - started,
        'parent_cpu_seconds_with_load': time.process_time() - cpu_start,
        'python': platform.python_version(), 'system': platform.platform(),
        'torch': torch_version, 'cuda_device': device,
    })
    first_timeout = next((i for i, r in enumerate(records) if r['latency_ms'] >= 4000), len(records))
    truncated = [r if i < first_timeout else {**r, 'predicted': None} for i, r in enumerate(records)]
    result['score_with_4s_early_stop'] = evaluate_records(truncated)['score']
    result['first_4s_timeout_id'] = records[first_timeout]['id'] if first_timeout < len(records) else None
    result['by_source'] = {
        source: evaluate_records([r for r in records if r['source'] == source])
        for source in dict.fromkeys(r['source'] for r in records) if source
    }
    (destination / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (destination / 'predictions.jsonl').write_text(
        ''.join(json.dumps({'id': r['id'], 'skill_id': r['predicted']}, ensure_ascii=False) + '\n' for r in records),
        encoding='utf-8',
    )
    print({key: result[key] for key in ('accuracy', 'macro_f1', 'latency_points', 'score', 'peak_process_tree_rss_mib')})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--warmup', type=int, default=1)
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.warmup < 0:
        parser.error('limit must be positive and warmup must be nonnegative')
    benchmark(solution, args.input, args.output, args.limit, args.warmup)


if __name__ == '__main__':
    main()
