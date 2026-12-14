"""Simulate marks, and score only voxels outside the annotated planes."""
from dataclasses import dataclass
import numpy as np
from numba import njit

from foldline import split
from .baselines import geodesic

METHODS = ('face', 'chamfer', 'flat', 'mask', 'guided')


@dataclass(frozen=True)
class Problem:
    mask: np.ndarray
    markers: np.ndarray
    guide: np.ndarray


def setup(reference, upstream, scan, pattern):
    if reference.shape != scan.shape or scan.shape != upstream.shape or scan.ndim != 3:
        raise ValueError('Mismatched dimensions')
    planes = np.zeros_like(upstream, dtype=bool)
    if pattern == 'cross':
        for axis, size in enumerate(upstream.shape):
            np.swapaxes(planes, 0, axis)[size // 2] = True
    elif pattern == 'parallel':
        stride = upstream.shape[0] // 2
        planes[stride // 2::stride] = True
    else:
        raise ValueError('Unknown trace plan')
    seeds = np.zeros(reference.shape, dtype=np.uint16)
    traced = planes & upstream
    seeds[traced] = reference[traced]
    return Problem(upstream, seeds, scan), planes


def predict(problem, name):
    m, s, g = problem.mask, problem.markers, problem.guide
    if not np.any(s):
        return np.zeros_like(s), None
    if name == 'face':
        return geodesic(m, s), None
    if name == 'chamfer':
        return geodesic(m, s, 26), None
    if name not in METHODS:
        raise ValueError('Unknown method')
    r = split(m, s, g if name == 'guided' else None, isotropic=name == 'flat')
    return r.labels, r.review


@njit(cache=True)
def _contacts(target, pred, valid):
    """Face-adjacent foreground pairs that belong to different reference sheets."""
    edges = hits = merged = 0
    plane, line = target.shape[1] * target.shape[2], target.shape[2]
    truth = target.ravel()
    p = pred.ravel()
    ok = valid.ravel()
    for i in range(truth.size):
        if not ok[i]:
            continue
        for j in (i + 1, i + line, i + plane):
            if j >= truth.size:
                continue
            if j == i + 1 and j % line == 0:
                continue
            if j == i + line and j // plane != i // plane:
                continue
            if ok[j] and truth[i] != truth[j]:
                edges += 1
                hits += int(p[i] == truth[i] and p[j] == truth[j])
                merged += int(p[i] != 0 and p[i] == p[j])
    return edges, hits, merged


def measure(reference, problem, planes, pred, review):
    support, markers = problem.mask, problem.markers
    known = markers != 0
    if not np.array_equal(pred[known], markers[known]) or np.any(pred[~support]):
        raise AssertionError('A marker was moved or a background voxel was invented')
    test = (reference != 0) & ~planes
    valid = test & support
    comparison = reference[valid]
    assignment = pred[valid]
    correct = comparison == assignment
    marked = np.bincount(markers.ravel(), minlength=65536) > 0
    volume = np.bincount(comparison, minlength=65536)
    good = np.bincount(comparison[correct], minlength=65536)
    edges, hits, merged = _contacts(reference, pred, valid)
    result = dict(support=int(support.sum()), seeds=int(known.sum()),
                  off_plane_reference=int(test.sum()), eligible=int(valid.sum()),
                  off_reference=int((support & ~planes & ~test).sum()),
                  unmarked_id=int(volume[~marked].sum()),
                  right=int(correct.sum()), wrong=int(((~correct) & (assignment != 0)).sum()),
                  unknown=int((assignment == 0).sum()),
                  instances=int(np.count_nonzero(volume)),
                  per_instance_sum=float((good[volume > 0] / volume[volume > 0]).sum()),
                  edges=edges, edge_right=hits, merged=merged)
    if review is not None:
        queue = review[valid]
        flagged = (queue >= 175) & (assignment > 0)
        result.update(reviewed=int(flagged.sum()), flagged_errors=int((flagged & ~correct).sum()))
    return result

