"""Secondary development-only study of optional inspection masks."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json
import sys

import numpy as np

from .evaluate import checked, entries, read_inputs, signature, store
from .tasks import setup, predict
from foldline.guard import inspection, touching


def sample(reference, problem, planes):
    p, r = predict(problem, 'guided')
    valid = (reference > 0) & ~planes & problem.mask
    assigned = valid & (p != 0)
    contact = touching(reference, valid) & assigned
    error = assigned & (p != reference)
    primary = assigned & (r >= 175)
    expanded = assigned & inspection(p, r, problem.markers)
    if np.any(primary & ~expanded):
        raise ValueError('Lost a primary review voxel.')
    stats = dict(eligible=int(valid.sum()), assigned=int(assigned.sum()),
                 contact=int(contact.sum()), errors=int(error.sum()))
    for k, q in [('primary', primary), ('expanded', expanded)]:
        stats[k + '_held'] = int(q.sum())
        stats[k + '_errors'] = int((error & q).sum())
        stats[k + '_contact'] = int((contact & q).sum())
    return stats


def aggregate(records):
    totals = sum((Counter(r) for r in records), Counter())
    obj = dict(n=len(records), totals=dict(totals))
    for k in ['primary', 'expanded']:
        held = totals[k + '_held']
        hits = totals[k + '_errors']
        kept = totals['assigned'] - held
        obj[k] = dict(assigned_held=held / totals['assigned'],
                      error_capture=hits / totals['errors'],
                      contact_capture=totals[k + '_contact'] / totals['contact'],
                      eligible_kept=kept / totals['eligible'],
                      kept_accuracy=1 - (totals['errors'] - hits) / kept)
    return obj


def run(folder, output):
    own = Path(__file__).resolve()
    h = hashlib.sha256(signature().encode())
    for p in (own, own.parents[1] / 'foldline' / 'guard.py'):
        h.update(p.read_bytes().replace(b'\r\n', b'\n'))
    version = h.hexdigest()
    root = folder / 'work' / version / 'guard'
    root.mkdir(parents=True, exist_ok=True)
    results = []
    with checked(folder) as zf:
        group = [(k, v) for k, v in entries(zf, 'development').items()
                 if (folder / 'semantic' / (k + '_mask.nrrd')).is_file()]
        if len(group) != 49:
            raise ValueError('Expected 49 matched development blocks.')
        for k, src in group:
            checkpoint = root / (k + '.json')
            y, mask, g, digest = read_inputs(folder, zf, k, src, 'upstream')
            record = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else {}
            if record.get('sha256') != digest or record.get('version') != version:
                problem, planes = setup(y, mask, g, 'cross')
                record = dict(version=version, sha256=digest, data=sample(y, problem, planes))
                store(checkpoint, record)
                del problem, planes
            results.append(record['data'])
            del y, mask, g
            print('Complete', len(results), 'of 49', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    store(output, dict(source='EduceLab-Scrolls · PHercParis4', version=version,
                       primary_version=signature(), split='development', pilot=aggregate(results[:8]),
                       remaining=aggregate(results[8:]), all_blocks=aggregate(results)))
    print('Remaining development blocks', aggregate(results[8:])['expanded'])


if __name__ == '__main__':
    if sys.flags.optimize:
        raise SystemExit('Run without optimization flags.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.folder, args.output)

