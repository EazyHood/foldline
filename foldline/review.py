"""Offline proofing, independent of the frozen estimator and the benchmark."""
import base64
import gzip
import hashlib
from importlib import resources
import json
from pathlib import Path

import numpy as np


def identity(block):
    """Bind an edit to this crop, input labels, geometry, mask and scalar field."""
    h = hashlib.sha256(b'foldline-trace-v1\0')
    meta = [block.mask.shape, block.offset, block.meta]
    h.update(json.dumps(meta, sort_keys=True).encode())
    for a in (block.mask, block.seeds, block.guide):
        if a is None:
            h.update(b'none')
        else:
            h.update(a.dtype.str.encode())
            h.update(np.ascontiguousarray(a).view('u1'))
    return h.hexdigest()


def edited(block, path):
    """Only add positive labels. Never override a marker or write to the inputs."""
    if Path(path).stat().st_size > 16_000_000:
        raise ValueError('Edit file too large.')
    data = json.loads(Path(path).read_bytes())
    if (not isinstance(data, dict) or data.get('format') != 'foldline.trace.1'
            or data.get('input') != identity(block)):
        raise ValueError('These marks belong to another crop, guide or set of input markers.')
    points = data.get('marks')
    if not isinstance(points, list) or not 1 <= len(points) <= 250_000:
        raise ValueError('Expected 1..250000 new foreground marks.')
    seeds = block.seeds.copy()
    for p in points:
        if (not isinstance(p, list) or len(p) != 2 or any(type(i) is not int for i in p)
                or not 0 <= p[0] < seeds.size or not 1 <= p[1] <= 65535):
            raise ValueError('Each mark needs a valid flat ZYX index and an integer sheet ID.')
        i, label = p
        if not block.mask.flat[i] or seeds.flat[i]:
            raise ValueError('Place each new marker once on unmarked foreground.')
        seeds.flat[i] = label
    return seeds


def queue(review, tile=24, limit=12, inspect=None):
    """Non-overlapping tiles ranked within two lists. Each target is a real hit."""
    tasks = []
    first = 'competing' if inspect is None else 'withheld'
    for kind in (first, 'unassigned'):
        if kind == 'unassigned':
            selected = review == 255
        elif inspect is not None:
            selected = inspect
        else:
            selected = (review >= 175) & (review < 255)
        if not selected.any():
            continue
        dims = tuple((n+tile-1)//tile for n in review.shape)
        scores = selected
        for axis, length in enumerate(review.shape):
            scores = np.add.reduceat(scores, np.arange(0, length, tile), axis=axis, dtype=np.uint32)
        indices = (-scores.astype(np.int64).ravel()).argsort(kind='stable')[:limit]
        for idx in indices:
            count = int(scores.flat[idx])
            if not count:
                break
            start = np.asarray(np.unravel_index(idx, dims)) * tile
            sl = tuple(slice(i, i+tile) for i in start)
            pts = np.argwhere(selected[sl])
            med = np.median(pts, axis=0)
            closest = np.argmin(np.sum((pts-med)**2, axis=1))
            at = (pts[closest]+start).tolist()
            tasks.append(dict(kind=kind, voxels=count, local_zyx=at))
    return tasks


def preview(block):
    """Display contrast only. The scalar input to the estimator is unchanged."""
    if block.guide is None:
        return np.where(block.mask, 150, 20).astype('u1')
    a = block.guide
    lo, hi = np.percentile(a.ravel()[::max(1, a.size//350000)], [.5, 99.5])
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.full(block.mask.shape, 90, 'u1')
    out = np.empty_like(block.mask, dtype='u1')
    for i in range(len(a)):
        out[i] = np.clip((a[i].astype(float)-lo)*(255./(hi-lo)), 0, 255)
    return out


def viewer(path, block, result, tasks, truth=None, comparison=None, inspect=None):
    """A single file with only local arrays and first-party HTML/CSS/JS."""
    if max(block.mask.shape) > 1024:
        raise ValueError('The browser editor supports sides up to 1024. Select a smaller ROI.')
    ids = np.unique(block.seeds)
    info = dict(shape=block.mask.shape, offset=block.offset, input=identity(block),
                synthetic=truth is not None, started=result is not None,
                guide=block.guide is not None, ids=ids[ids > 0].tolist(),
                tasks=tasks, arrays=[])
    images = [('mask', block.mask, 'u1'), ('scan', preview(block), 'u1'),
              ('seeds', block.seeds, '<u2')]
    if result is not None:
        images += [('labels', result.labels, '<u2'), ('review', result.review, 'u1')]
    if inspect is not None:
        images.append(('inspect', inspect, 'u1'))
    if truth is not None:
        images.append(('truth', truth, '<u2'))
    if comparison is not None:
        images.append(('chamfer', comparison, '<u2'))
    info['arrays'] = [name for name, _, _ in images]
    html = resources.files('foldline').joinpath('desk.html').read_text(encoding='utf-8')
    before, after = html.split('<!--VOLUME-->')
    with path.open('w', encoding='utf-8', newline='\n') as dest:
        dest.write(before)
        dest.write('<script id="meta" type="application/json">')
        dest.write(json.dumps(info, separators=(',', ':')))
        dest.write('</script>\n')
        for name, arr, dtype in images:
            packed = gzip.compress(np.ascontiguousarray(arr, dtype=dtype).tobytes(),
                                   compresslevel=3, mtime=0)
            dest.write('<script id="data-' + name + '" type="application/octet-stream">')
            dest.write(base64.b64encode(packed).decode('ascii'))
            dest.write('</script>\n')
        dest.write(after)
