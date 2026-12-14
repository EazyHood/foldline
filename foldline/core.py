"""Follow the local plane of a sheet while preserving sparse human labels.

Geometry only. No training, image generation or interpretation. All distances use
voxel centers in a common, isotropic XYZ frame. Arrays are indexed in ZYX order.
"""
from dataclasses import dataclass
import heapq
from itertools import product
import math

import numpy as np
from numba import njit
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Result:
    labels: np.ndarray    # uint16, original seed IDs. Zero means not assigned.
    review: np.ndarray    # uint8, 0 exempt, 1..254 ambiguity, 255 unresolved.
    conflicts: int        # 2 x 2 x 2 cells containing more than one marked ID
    components: int       # face-connected foreground components
    unseeded: int         # foreground voxels without any anchor in their component


@njit(cache=True)
def _moments(image):
    """Sum the six unique gradient products in each 2 x 2 x 2 cell."""
    a, b, c = image.shape
    field = np.zeros(((a + 1) // 2, (b + 1) // 2, (c + 1) // 2, 6), np.float32)
    for z in range(1, a - 1):
        for y in range(1, b - 1):
            for x in range(1, c - 1):
                dz = image[z + 1, y, x] - image[z - 1, y, x]
                dy = image[z, y + 1, x] - image[z, y - 1, x]
                dx = image[z, y, x + 1] - image[z, y, x - 1]
                u = field[z // 2, y // 2, x // 2]
                u[0] += dz * dz
                u[1] += dy * dy
                u[2] += dx * dx
                u[3] += dz * dy
                u[4] += dz * dx
                u[5] += dy * dx
    return field


@njit(cache=True)
def _principal(field):
    """Six steps of power iteration. Sign is immaterial to the link cost."""
    axes = np.zeros((field.shape[0], 3), np.float32)
    for i in range(len(axes)):
        a, b, c, d, e, f = field[i]
        if a >= b and a >= c:
            z, y, x = 1., 0., 0.
        elif b >= c:
            z, y, x = 0., 1., 0.
        else:
            z, y, x = 0., 0., 1.
        for _ in range(6):
            z, y, x = (a * z + d * y + e * x, d * z + b * y + f * x,
                       e * z + f * y + c * x)
            length = math.sqrt(z * z + y * y + x * x)
            if length == 0:
                break
            z /= length
            y /= length
            x /= length
        axes[i, 0] = z
        axes[i, 1] = y
        axes[i, 2] = x
    return axes


def _orientation(image):
    smooth = ndi.gaussian_filter(image, 1.5, mode='nearest', output=np.float32, truncate=2.8)
    field = _moments(smooth)
    del smooth
    for i in range(6):
        ndi.gaussian_filter(field[..., i], 3., mode='reflect', truncate=2.8, output=field[..., i])
    return _principal(field.reshape(-1, 6)).reshape(*field.shape[:3], 3)


@njit(cache=True)
def _cells(mask, seeds):
    """Pack cell centers. Mixed marker cells are handled as local exceptions."""
    a, b, c = mask.shape
    centers = np.zeros(((a + 1) // 2, (b + 1) // 2, (c + 1) // 2, 4), np.float32)
    marks = np.zeros(centers.shape[:3], np.uint16)
    mixed = np.zeros(centers.shape[:3], np.uint8)
    for z in range(a):
        for y in range(b):
            for x in range(c):
                if not mask[z, y, x]:
                    continue
                i, j, k = z // 2, y // 2, x // 2
                u = centers[i, j, k]
                u[0] += z
                u[1] += y
                u[2] += x
                u[3] += 1
                mark = seeds[z, y, x]
                if mark:
                    if marks[i, j, k] and marks[i, j, k] != mark:
                        mixed[i, j, k] = 1
                    marks[i, j, k] = mark
    cells = centers.reshape(-1, 4)
    for i in range(cells.shape[0]):
        if cells[i, 3] > 0:
            for j in range(3):
                cells[i, j] /= cells[i, 3]
    return centers, marks, mixed


@njit(cache=True)
def _carry(centers, axes, marks, offsets, flat):
    """Two shortest source distances from *different* IDs for each anchor.

    After two distinct labels have reached an anchor no third label can improve
    either rank farther along the same path. Positive edge weights and a shared
    undirected graph make it safe to prune these fronts.
    """
    center = centers.reshape(-1, 4)
    normal = axes.reshape(-1, 3)
    origins = marks.ravel()
    count = marks.size
    who = np.zeros((count, 2), np.uint16)
    cost = np.full((count, 2), np.inf, np.float64)
    final = np.zeros(count, np.uint8)
    queue = [(0., np.int32(-1), np.uint16(0))]
    queue.pop()
    for i in range(count):
        if origins[i]:
            who[i, 0] = origins[i]
            cost[i, 0] = 0.
            queue.append((0., np.int32(i), origins[i]))
    while queue:
        t, k, label = heapq.heappop(queue)
        rank = final[k]
        if rank == 2 or who[k, rank] != label or t != cost[k, rank]:
            continue
        final[k] += 1
        nz, ny, nx = normal[k]
        z, y, x, _ = center[k]
        for offset in offsets:
            h = k + offset
            if final[h] == 2 or center[h, 3] == 0:
                continue
            if who[h, 0] == label:
                if cost[h, 0] <= t + 1.:
                    continue
            elif cost[h, 1] <= t + 1.:
                continue
            dz = center[h, 0] - z
            dy = center[h, 1] - y
            dx = center[h, 2] - x
            length2 = dz * dz + dy * dy + dx * dx
            if length2 > 43:
                continue
            az, ay, ax = normal[h]
            similarity = nz * az + ny * ay + nx * ax
            side = 1. if similarity >= 0. else -1.
            here = nz * dz + ny * dy + nx * dx
            there = side * (az * dz + ay * dy + ax * dx)
            crossing = max(0., abs((here + there) * .5) - .1)
            length = math.sqrt(length2)
            if flat:
                score = t + length
            else:
                bend = 1. - min(1., abs(similarity))
                score = t + length * (1. + 125. * bend) + 350. * crossing * crossing
            if score >= cost[h, 1]:
                continue
            if score < cost[h, 0]:
                if who[h, 0] != label:
                    cost[h, 1] = cost[h, 0]
                    who[h, 1] = who[h, 0]
                cost[h, 0], who[h, 0] = score, label
            elif who[h, 0] != label:
                cost[h, 1], who[h, 1] = score, label
            else:
                continue
            heapq.heappush(queue, (score, np.int32(h), label))
    return who[:, 0].copy().reshape(marks.shape), cost.reshape(marks.shape + (2,))


def _fronts(centers, normals, marks, flat):
    # Two cells of empty padding protect every address in the 80-edge stencil.
    padding = ((2, 2), (2, 2), (2, 2), (0, 0))
    origins = np.pad(marks, 2)
    _, b, c = origins.shape
    offsets = np.array([(z * b + y) * c + x
                        for z, y, x in product(range(-2, 3), repeat=3)
                        if 0 < z*z + y*y + x*x <= 6], dtype=np.int32)
    labels, costs = _carry(np.pad(centers, padding), np.pad(normals, padding),
                           origins, offsets, flat)
    return labels[2:-2, 2:-2, 2:-2], costs[2:-2, 2:-2, 2:-2]


@njit(cache=True)
def _lift(mask, seeds, normals, centers, labels, costs, mixed, flat):
    """Refine cell labels back onto the original foreground support."""
    out = seeds.copy()
    priority = np.zeros(mask.shape, np.uint8)
    for z in range(mask.shape[0]):
        for y in range(mask.shape[1]):
            for x in range(mask.shape[2]):
                if not mask[z, y, x] or seeds[z, y, x]:
                    continue
                i, j, k = z // 2, y // 2, x // 2
                a, b, c = normals[i, j, k]
                best, chosen, risk = np.inf, 0, 255
                for u in range(max(i - 1, 0), min(i + 2, labels.shape[0])):
                    for v in range(max(j - 1, 0), min(j + 2, labels.shape[1])):
                        for w in range(max(k - 1, 0), min(k + 2, labels.shape[2])):
                            if not labels[u, v, w]:
                                continue
                            dz = centers[u, v, w, 0] - z
                            dy = centers[u, v, w, 1] - y
                            dx = centers[u, v, w, 2] - x
                            delta = 0. if flat else dz * a + dy * b + dx * c
                            d = dz * dz + dy * dy + dx * dx + 6 * delta * delta
                            if d >= best:
                                continue
                            best = d
                            chosen = labels[u, v, w]
                            first, second = costs[u, v, w]
                            risk = 1 + int(253 * (1. + first) / (1. + second))
                out[z, y, x] = chosen
                priority[z, y, x] = 254 if mixed[i, j, k] and chosen else risk
    return out, priority


def _support(mask, seeds):
    """Label connected components and record which seed IDs occur in each."""
    parts, count = ndi.label(mask)
    marked = seeds != 0
    keys = parts[marked].astype(np.uint64) * 65536 + seeds[marked]
    seen = np.zeros(count + 1, dtype=bool)
    seen[0] = True
    seen[parts[marked]] = True
    eligible = seen[parts]
    missed = eligible.size - int(np.count_nonzero(eligible))
    return parts, count, np.unique(keys), eligible, missed


@njit(cache=True)
def _guard(parts, legal, labels, review, mask):
    """Never invent a label in a component in which it was not supplied."""
    for i in range(labels.size):
        if mask[i] and labels[i]:
            key = np.uint64(parts[i]) * np.uint64(65536) + np.uint64(labels[i])
            pos = np.searchsorted(legal, key)
            if pos == len(legal) or legal[pos] != key:
                labels[i] = 0
        if mask[i] and labels[i] == 0:
            review[i] = 255


def _binary(values, name):
    a = np.asarray(values)
    if a.dtype.kind not in 'bui' or a.min() < 0 or a.max() > 1:
        raise ValueError(name + ' must contain only integer 0 and 1')
    return np.ascontiguousarray(a, dtype=bool)


def split(mask, seeds, image=None, *, isotropic=False):
    """Split touching sheets using sparse labels and an optional registered scan.

    Input arrays share a ZYX shape and an isotropic grid. Provide binary foreground
    and uint16 compatible markers. Zeros in seeds are unknown. A missing image uses
    the indicator of the mask as the scalar field. The isotropic switch is a control
    that keeps the anchor graph but turns off all orientation terms.
    """
    shape = np.shape(mask)
    if len(shape) != 3 or min(shape) < 3 or max(shape) > 4096 or math.prod(shape) > 2**25:
        raise ValueError('Use a 3-D ROI of at most 33,554,432 voxels with sides 3 to 4096.')
    fg = _binary(mask, 'mask')
    y = np.asarray(seeds)
    if y.shape != shape or y.dtype.kind not in 'ui' or y.min() < 0 or y.max() > 65535:
        raise ValueError('Expected integer markers with IDs 0 to 65535 in the mask frame.')
    y = np.ascontiguousarray(y, dtype=np.uint16)
    if not y.any() or np.any(y[~fg]):
        raise ValueError('Place at least one marker. All markers must lie on foreground.')
    signal = np.asarray(image) if image is not None else fg
    if signal.shape != shape or signal.dtype.kind not in 'buif' or not np.isfinite(signal).all():
        raise ValueError('The guide must be a registered finite scalar array.')
    if np.min(signal) == np.max(signal) and not isotropic:
        signal = fg
    if float(signal.max()) > 1.e12 or float(signal.min()) < -1.e12:
        raise ValueError('Rescale extreme guide values before use.')
    centers, marks, mixed = _cells(fg, y)
    if isotropic:
        axes = np.zeros((*marks.shape, 3), dtype=np.float32)
    else:
        axes = _orientation(signal)
    labels, costs = _fronts(centers, axes, marks, isotropic)
    out, review = _lift(fg, y, axes, centers, labels, costs, mixed, isotropic)
    del labels, costs, centers, axes, marks
    parts, n, keys, eligible, unmarked = _support(fg, y)
    del eligible
    _guard(parts.ravel(), keys, out.ravel(), review.ravel(), fg.ravel())
    return Result(out, review, int(mixed.sum()), int(n), unmarked)

