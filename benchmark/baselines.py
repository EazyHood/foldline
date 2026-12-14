"""Full-resolution seeded paths on exactly the same binary support."""
from itertools import product
import numpy as np
from numba import njit


@njit(cache=True)
def _bfs(a, labels):
    """Unit face distance with an ordinary FIFO. First arrival breaks ties."""
    plane, line = a.shape[1] * a.shape[2], a.shape[2]
    q = np.empty(np.count_nonzero(a), np.int32)
    f, y = a.ravel(), labels.ravel()
    end = 0
    for i in range(y.size):
        if y[i]:
            q[end] = i
            end += 1
    start = 0
    while start < end:
        i = q[start]
        start += 1
        for h in (i - plane, i + plane, i - line, i + line, i - 1, i + 1):
            if f[h] and not y[h]:
                y[h] = y[i]
                q[end] = h
                end += 1


@njit(cache=True)
def _chamfer(a, labels, offsets, lengths):
    """Dial's algorithm with 18 reusable buckets. 10 / 14 / 17 chamfer metric."""
    fg, y = a.ravel(), labels.ravel()
    inf = np.int32(2**31 - 1)
    d = np.full(y.size, inf, np.int32)
    bins = [[np.int32(-1)] for _ in range(18)]
    for bucket in bins:
        bucket.pop()
    pending = 0
    for i in range(y.size):
        if y[i]:
            bins[0].append(np.int32(i))
            d[i] = 0
            pending += 1
    t = 0
    while pending:
        active = bins[t % 18]
        for i in active:
            pending -= 1
            if d[i] != t:
                continue
            for j in range(len(offsets)):
                h = i + offsets[j]
                if not fg[h]:
                    continue
                after = t + lengths[j]
                if after < d[h]:
                    d[h] = after
                    y[h] = y[i]
                    bins[after % 18].append(np.int32(h))
                    pending += 1
        active.clear()
        t += 1


def geodesic(mask, seeds, neighbors=6):
    """No intensity or orientation data. Diagonal moves can span touching corners."""
    m, pred = np.pad(mask, 1), np.pad(seeds, 1)
    if neighbors == 6:
        _bfs(m, pred)
    elif neighbors == 26:
        _, b, c = m.shape
        pairs = [((z * b + y) * c + x, (0, 10, 14, 17)[abs(z) + abs(y) + abs(x)])
                 for z, y, x in product((-1, 0, 1), repeat=3) if z or y or x]
        steps, lengths = np.asarray(pairs, dtype=np.int32).T.copy()
        _chamfer(m, pred, steps, lengths)
    else:
        raise ValueError('Choose six or 26 neighbors.')
    return pred[1:-1, 1:-1, 1:-1].copy()

