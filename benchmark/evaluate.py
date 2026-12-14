"""Evaluate a complete spatial subset and emit only aggregate geometry statistics.

All local checkpoints belong under the user's private input folder. The final
report aggregates them without recording coordinates or individual predictions.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import nrrd
import numpy as np

from .source import checked, entries, read, DIGEST
from .tasks import METHODS, setup, predict, measure


def signature():
    root = Path(__file__).resolve().parents[1]
    selected = ['foldline/core.py', 'benchmark/baselines.py', 'benchmark/source.py',
                'benchmark/tasks.py', 'benchmark/evaluate.py', 'benchmark/prepare.py',
                'requirements.txt', 'PROTOCOL.md']
    h = hashlib.sha256()
    for p in selected:
        h.update(p.encode('ascii') + b'\0' + (root / p).read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


def read_inputs(folder, zf, key, release, support):
    target = np.ascontiguousarray(read(zf, release))
    guide = np.ascontiguousarray(read(zf, release.replace('_mask.nrrd', '_volume.nrrd')))
    if target.shape != (256, 256, 256) or guide.shape != target.shape or target.dtype.kind not in 'ui':
        raise ValueError('Unexpected release geometry')
    if target.min() < 0 or target.max() > 65535 or not np.all(np.isfinite(guide)):
        raise ValueError('Unexpected release values')
    target = target.astype(np.uint16, copy=False)
    if support == 'oracle':
        foreground = target > 0
        data_hash = 'oracle'
    else:
        src = folder / 'semantic' / (key + '_mask.nrrd')
        raw, _ = nrrd.read(str(src), index_order='C')
        if raw.shape != guide.shape or raw.min() < 0 or raw.max() > 1:
            raise ValueError('Expected the matching binary release')
        foreground = np.ascontiguousarray(raw > 0)
        data_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    return target, foreground, guide, data_hash


def divide(n, d):
    return n / d if d else None


def accuracy(row):
    return row['right'] / row['eligible'] if row['eligible'] else 0.


def combine(results, method):
    items = [record[method] for record in results]
    totals = sum((Counter(t) for t in items), Counter())
    seconds = np.array([r['seconds'] for r in items])
    scores = np.array([accuracy(row) for row in items])
    n = totals['eligible']
    if totals['right'] + totals['unknown'] + totals['wrong'] != n:
        raise ArithmeticError('Incomplete denominator')
    summary = {
        'mean_accuracy': float(scores.mean()),
        'median_accuracy': float(np.median(scores)),
        'min_accuracy': float(scores.min()),
        'max_accuracy': float(scores.max()),
        'pooled_accuracy': divide(totals['right'], n),
        'id_recall_macro': divide(totals['per_instance_sum'], totals['instances']),
        'off_plane_volume_recovered': divide(totals['right'], totals['off_plane_reference']),
        'edge_both_correct': divide(totals['edge_right'], totals['edges']),
        'edge_collapse': divide(totals['merged'], totals['edges']),
        'review_share_of_assigned': divide(totals['reviewed'], n - totals['unknown'])
                                      if 'reviewed' in items[0] else None,
        'error_capture': divide(totals['flagged_errors'], totals['wrong'])
                         if 'reviewed' in items[0] else None,
        'review_error_rate': divide(totals['flagged_errors'], totals['reviewed']),
        'total_s': float(seconds.sum()), 'median_s': float(np.median(seconds)),
    }
    for key in sorted(set().union(*(t.keys() for t in items)) - {'seconds', 'per_instance_sum'}):
        summary[key] = int(totals[key])
    return summary


def paired(results, comp):
    """Descriptive paired resampling. Neighboring cubes may not be independent."""
    diff = np.array([accuracy(t['guided']) - accuracy(t[comp]) for t in results])
    gen = np.random.default_rng(7322)
    draws = gen.choice(diff, (10000, len(diff)), replace=True).mean(axis=1)
    return dict(versus=comp, mean_difference=float(diff.mean()),
                median_difference=float(np.median(diff)), improved=int((diff > 0).sum()),
                unchanged=int((diff == 0).sum()), reduced=int((diff < 0).sum()),
                resampled_centers_95=np.quantile(draws, [.025, .975]).tolist(),
                omit_one_range=[float((diff.sum() - diff.max()) / (len(diff) - 1)),
                                float((diff.sum() - diff.min()) / (len(diff) - 1))])


def schedule(mode):
    if mode == 'main':
        return 'upstream', 'cross', METHODS
    if mode == 'parallel':
        return 'upstream', 'parallel', ('face', 'chamfer', 'guided')
    if mode == 'oracle':
        return 'oracle', 'cross', ('face', 'chamfer', 'guided')
    raise ValueError('Unknown evaluation mode')


def store(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def run(folder, split, mode, report, start, stride):
    support, pattern, methods = schedule(mode)
    version = signature()
    print('Protocol', version, 'split', split, mode, flush=True)
    root = folder / 'work' / version / split / mode
    root.mkdir(exist_ok=True, parents=True)
    records = []
    hashes = hashlib.sha256()
    with checked(folder) as zf:
        group = entries(zf, split)
        if support == 'upstream' and split == 'development':
            group = {k: v for k, v in group.items() if (folder / 'semantic' / (k + '_mask.nrrd')).is_file()}
            if len(group) != 49:
                raise ValueError('First run benchmark.prepare for the development split.')
        for i, (key, release) in enumerate(group.items()):
            progress = root / (key + '.json')
            if i % stride != start:
                continue
            record = json.loads(progress.read_text()) if progress.is_file() else {}
            if any(name not in record for name in methods):
                y, mask, scan, sha = read_inputs(folder, zf, key, release, support)
                if record.get('input', sha) != sha:
                    raise ValueError('Input changed since last run')
                problem, planes = setup(y, mask, scan, pattern)
                for name in methods:
                    if name in record:
                        continue
                    then = time.perf_counter()
                    labels, check = predict(problem, name)
                    seconds = time.perf_counter() - then
                    stats = measure(y, problem, planes, labels, check)
                    record[name] = dict(**stats, seconds=seconds)
                    record['input'] = sha
                    store(progress, record)
                    del labels, check
                del y, mask, scan, planes, problem
            print('Finished', i + 1, 'of', len(group), flush=True)
        if stride > 1:
            print('Shard complete. Run again without --shard to combine and verify.', flush=True)
            return
        for key in group:
            record = json.loads((root / (key + '.json')).read_text())
            for k in ('seeds', 'support', 'eligible', 'off_plane_reference', 'edges'):
                if len({record[m][k] for m in methods}) != 1:
                    raise ValueError('Inconsistent evaluation support')
            if support == 'upstream':
                h = hashlib.sha256((folder / 'semantic' / (key + '_mask.nrrd')).read_bytes()).digest()
                if h.hex() != record['input']:
                    raise ValueError('Input changed. Re-evaluate.')
                hashes.update(h)
            records.append(record)
    if signature() != version:
        raise RuntimeError('Implementation changed during evaluation.')
    counts = [r['guided']['eligible'] for r in records]
    aggregate = dict(source='EduceLab-Scrolls · PHercParis4', archive_sha256=DIGEST, version=version,
                     split=split, mode=mode, pattern=pattern, foreground=support, n=len(records),
                     upstream_hash=hashes.hexdigest() if support == 'upstream' else None,
                     empty=int(sum(n == 0 for n in counts)),
                     python=platform.python_version(), metrics={m: combine(records, m) for m in methods},
                     paired=[paired(records, m) for m in methods if m != 'guided'])
    report.parent.mkdir(exist_ok=True, parents=True)
    store(report, aggregate)
    for m, summary in aggregate['metrics'].items():
        print(m, 'mean accuracy', round(summary['mean_accuracy'], 6),
              'correct / wrong / missed', *(summary[k] for k in ['right', 'wrong', 'unknown']))


if __name__ == '__main__':
    if sys.flags.optimize:
        raise RuntimeError('Run without optimization flags.')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('split', choices=['development', 'reserved'])
    ap.add_argument('mode', choices=['main', 'parallel', 'oracle'])
    ap.add_argument('output', type=Path)
    ap.add_argument('--shard', nargs=2, type=int, default=(0, 1), metavar=('INDEX', 'COUNT'))
    args = ap.parse_args()
    if not 0 <= args.shard[0] < args.shard[1]:
        ap.error('Invalid shard')
    run(args.folder, args.split, args.mode, args.output, *args.shard)

