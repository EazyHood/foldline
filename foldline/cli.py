"""Small-volume seeded sheet separation and an offline annotation loop."""
import argparse
from pathlib import Path
import sys

import nrrd
import numpy as np

from .core import split
from .guard import inspection
from .example import example
from .review import edited, identity, queue, viewer
from .volumes import Block, destination, fresh, load, save_json, write


def package(folder, block, fmt, keep=None, desk=False, truth=None, comparison=None, guard=False):
    m, y, g = block.mask, block.seeds, block.guide
    if keep is not None and (not 1 <= keep <= 65535 or not np.any(y == keep)):
        raise ValueError('--keep needs a nonzero ID present in the input markers.')
    if block.surface is not None and keep is None:
        raise ValueError('Supply --keep with --surface to choose a single sheet.')
    if not y.any() and not desk:
        raise ValueError('Supply --seeds, load --edits, or open an unmarked ROI with --desk.')
    if guard and not y.any():
        raise ValueError('--guard requires an existing set of markers.')
    result = split(m, y, g) if y.any() else None
    inspect = None
    data = dict(format='foldline.1', input_sha256=identity(block),
                shape_zyx=m.shape, offset_zyx=block.offset, physical_frame_xyz=block.meta,
                foreground=int(m.sum()), marked=int(np.count_nonzero(y)), guide=g is not None,
                ids=np.unique(y[y > 0]).tolist(), keep=keep,
                stage='split' if result else 'place marks', files={})
    files = data['files']

    def volume(name, arr):
        files[name] = write(folder, name, arr, fmt, block)

    volume('markers', y)
    tasks = []
    if result:
        pred, priority = result.labels, result.review
        tasks = queue(priority)
        data.update(components=result.components, mixed_cells=result.conflicts,
                    unseeded_foreground=result.unseeded, unassigned=int((priority == 255).sum()),
                    competing=int(((priority >= 175) & (priority < 255)).sum()),
                    assigned=int(np.count_nonzero(pred)), targets=tasks)
        if data['assigned'] + data['unassigned'] != data['foreground']:
            raise ArithmeticError('Inconsistent foreground coverage.')
        volume('labels', pred)
        volume('review', priority)
        if guard:
            inspect = inspection(pred, priority, y)
            tasks = queue(priority, inspect=inspect)
            data.update(withheld=int(inspect.sum()), targets=tasks)
            volume('inspect', inspect.astype('u1'))
            safe = pred.copy()
            safe[inspect] = 0
            volume('guarded', safe)
            del safe
        if keep is not None:
            selected = pred == keep
            data['kept_voxels'] = int(selected.sum())
            volume('sheet', selected.astype('u1'))
            if guard:
                subset = selected & ~inspect
                data['guarded_voxels'] = int(subset.sum())
                volume('guarded-sheet', subset.astype('u1'))
            if block.surface is not None:
                clipped = (selected & (block.surface > 0)).astype('u1')
                data['surface_voxels'] = int(clipped.sum())
                volume('surface', clipped)
                if guard:
                    core = clipped & ~inspect
                    data['guarded_surface_voxels'] = int(core.sum())
                    volume('guarded-surface', core.astype('u1'))
    if truth is not None:
        volume('mask', m.astype('u1'))
        volume('guide', g)
        volume('truth', truth)
        on = (truth > 0) & (y == 0)
        data['synthetic'] = dict(eligible=int(on.sum()),
                                 correct=int((result.labels[on] == truth[on]).sum()))
        if comparison is not None:
            data['synthetic']['chamfer_correct'] = int((comparison[on] == truth[on]).sum())
    if desk:
        viewer(folder / 'review.html', block, result, tasks, truth, comparison, inspect)
        files['desk'] = 'review.html'
    save_json(folder / 'summary.json', data)
    return data


def run(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('example', help='Split a synthetic stack and open review.html locally.')
    process = sub.add_parser('split', help='Separate labels in an isotropic registered ZYX crop.')
    process.add_argument('mask', type=Path, help='3-D integer 0/1 foreground.')
    for parser in (demo, process):
        parser.add_argument('output', type=Path, help='New directory for this run.')
        parser.add_argument('--format', choices=['nrrd', 'zarr'], default='zarr')
    process.add_argument('--seeds', type=Path, help='Integer ID marks. Leave 0 for unknown voxels.')
    process.add_argument('--guide', type=Path, help='Original aligned scalar scan.')
    process.add_argument('--origin', nargs=3, type=int, metavar=('Z', 'Y', 'X'))
    process.add_argument('--shape', nargs=3, type=int, metavar=('D', 'H', 'W'))
    process.add_argument('--roi-seeds', action='store_true', help='Markers already match the crop.')
    process.add_argument('--keep', type=int, help='Also export this sheet as a 0/1 foreground.')
    process.add_argument('--surface', type=Path, help='Aligned 0/1 surface to clip to --keep ID.')
    process.add_argument('--guard', action='store_true',
                         help='Also export labels withholding contested voxels and contact bands.')
    process.add_argument('--desk', action='store_true', help='Include a private offline review.html.')
    process.add_argument('--edits', type=Path, help='Apply new points from the previous review.html.')
    a = p.parse_args(argv)
    if a.command == 'example':
        target = fresh(a.output)
        m, y, g, truth = example()
        block = Block(m, y, g, None, (0, 0, 0), {})
        with destination(target) as temp:
            info = package(temp, block, a.format, keep=41, desk=True, truth=truth)
    else:
        if (a.origin is None) != (a.shape is None):
            p.error('Specify --origin and --shape together.')
        if a.roi_seeds and a.seeds is None:
            p.error('--roi-seeds requires --seeds.')
        target = fresh(a.output, [a.mask, a.seeds, a.guide, a.surface, a.edits])
        block = load(a.mask, a.seeds, a.guide, a.surface, a.origin, a.shape, a.roi_seeds)
        if a.edits:
            block.seeds = edited(block, a.edits)
        with destination(target) as temp:
            info = package(temp, block, a.format, keep=a.keep, desk=a.desk, guard=a.guard)
    print('Stage', info['stage'], '· foreground', info['foreground'], '· marked', info['marked'])
    if 'assigned' in info:
        print('Assigned', info['assigned'], '· competing', info['competing'],
              '· unresolved', info['unassigned'])
    if 'withheld' in info:
        print('Withheld for inspection', info['withheld'], '· raw exports untouched')
    if info.get('guarded_surface_voxels') == 0:
        print('Warning. No selected surface remains after guarding.', file=sys.stderr)
    if info.get('surface_voxels') == 0:
        print('Warning. The selected surface is empty. Check registration.', file=sys.stderr)
    if 'desk' in info['files']:
        print('Open review.html locally. This file embeds your crop.')
    return info


def main():
    try:
        run()
    except (OSError, ValueError, TypeError, nrrd.NRRDError) as exc:
        raise SystemExit('foldline · ' + str(exc)) from exc
