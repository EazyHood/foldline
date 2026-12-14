"""Offline checks of marker fidelity, the queue and all comparison scores."""
import heapq
import unittest
from itertools import product

import numpy as np

from benchmark.baselines import geodesic
from benchmark.evaluate import combine
from benchmark.tasks import setup, measure
from foldline import split
from foldline.core import _cells, _fronts
from foldline.example import example


def reference_grid(m, y, diagonal):
    """Small independent heap-based solution for a binary grid."""
    offsets = [p for p in product(range(-1, 2), repeat=3)
               if any(p) and (diagonal or sum(map(abs, p)) == 1)]
    costs = {}
    for coord in np.argwhere(y):
        p = tuple(coord)
        label = int(y[p])
        queue = [(0, p)]
        d = costs.setdefault(label, {})
        while queue:
            t, u = heapq.heappop(queue)
            if u in d and d[u] <= t:
                continue
            d[u] = t
            for delta in offsets:
                v = tuple(i + j for i, j in zip(u, delta))
                if all(0 <= i < n for i, n in zip(v, m.shape)) and m[v]:
                    weight = (0, 10, 14, 17)[sum(map(abs, delta))]
                    if v not in d or d[v] > t + weight:
                        heapq.heappush(queue, (t + weight, v))
    return costs


class Checks(unittest.TestCase):
    def test_baselines(self):
        for seed in range(4):
            m = np.random.default_rng(seed).random((6, 7, 9)) > .43
            s = np.zeros(m.shape, dtype=np.uint16)
            s[0, 0, 0], s[3, 4, 5], s[-1, -1, -1] = 41, 41, 65535
            m[s > 0] = True
            for k in [6, 26]:
                distances = reference_grid(m, s, k == 26)
                answer = geodesic(m, s, k)
                for p in np.ndindex(m.shape):
                    best = min((d[p] for d in distances.values() if p in d), default=None)
                    self.assertEqual(bool(answer[p]), best is not None)
                    if best is not None:
                        self.assertEqual(distances[answer[p]][p], best)

    def test_two_closest_distinct_ids_on_odd_grid(self):
        shape = (9, 11, 13)
        m = np.ones(shape, bool)
        s = np.zeros(shape, np.uint16)
        s[1, 2, 3], s[3, 4, 5], s[8, 10, 12], s[1, 10, 1] = 7, 7, 11, 19
        c, marks, _ = _cells(m, s)
        labels, distances = _fronts(c, np.zeros((*marks.shape, 3), np.float32), marks, True)
        # Solve each single-marker problem on a dense adjacency matrix.
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial.distance import cdist
        points = np.indices(marks.shape).reshape(3, -1).T
        graph = cdist(c[..., :3].reshape(-1, 3), c[..., :3].reshape(-1, 3))
        graph[(cdist(points, points)**2 > 6.000001) | (graph > 43**.5)] = 0
        candidates = np.stack([dijkstra(graph, indices=np.flatnonzero(marks.ravel() == name)).min(0)
                               for name in (7, 11, 19)], axis=1)
        np.testing.assert_allclose(np.sort(candidates, axis=1)[:, :2],
                                   distances.reshape(-1, 2), atol=2e-6, rtol=1e-6)
        self.assertTrue(np.all(np.isin(labels, [7, 11, 19])))

    def test_disjoint_sheets_and_gaps(self):
        m = np.zeros((11, 9, 13), bool)
        m[:, :, 2:4] = True
        m[:, :, 5:7] = True
        m[:, :, 8] = True
        s = np.zeros(m.shape, np.uint16)
        s[:, 4, 2:4] = 1
        s[:, 4, 5:7] = 65535
        r = split(m, s)
        self.assertEqual(r.components, 3)
        self.assertEqual(r.unseeded, 99)
        self.assertFalse(np.any(r.labels[..., 8]))
        self.assertTrue(np.all(r.review[..., 8] == 255))
        self.assertFalse(np.any(r.labels[~m]))
        self.assertTrue(np.all(np.isin(r.labels[..., 2:4], [0, 1])))
        self.assertTrue(np.all(np.isin(r.labels[..., 5:7], [0, 65535])))
        np.testing.assert_array_equal(r.labels[s > 0], s[s > 0])

    def test_mixed_markers_do_not_overwrite_manual_work(self):
        a = np.ones((8, 9, 10), np.uint8)
        s = np.zeros(a.shape, np.uint16)
        s[0, 0, 0] = 11
        s[1, 1, 1] = 12
        r = split(a, s)
        self.assertEqual(r.conflicts, 1)
        self.assertEqual(r.review[0, 1, 0], 254)
        np.testing.assert_array_equal(r.labels[s > 0], s[s > 0])
        self.assertFalse(r.review[s > 0].any())

    def test_fixture_determinism_and_inputs(self):
        m, s, g, y = example((41, 53, 79))
        originals = [a.copy() for a in (m, s, g)]
        a = split(m, s, g)
        b = split(np.asfortranarray(m), s, g)
        for before, after in zip(originals, (m, s, g)):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.review, b.review)
        self.assertGreater((a.labels[y > 0] == y[y > 0]).mean(), .84)
        self.assertTrue(np.all(np.isin(a.labels, np.unique(s))))

    def test_reference_labels_off_the_cuts_are_never_features(self):
        m, _, g, y = example((32, 32, 48))
        p, hidden = setup(y, m, g, 'cross')
        copy = y.copy()
        copy[~hidden] = 64991
        other, _ = setup(copy, m, g, 'cross')
        for key in ['mask', 'guide', 'markers']:
            np.testing.assert_array_equal(getattr(p, key), getattr(other, key))
        self.assertFalse(np.shares_memory(p.markers, y))
        self.assertFalse(np.any(p.markers[~hidden]))

    def test_scores_retain_abstentions_and_unknown_ids(self):
        y = np.ones((5, 5, 6), np.uint16)
        y[..., 3:] = 2
        y[0, 0, 0] = 3
        m = y > 0
        m[1, 0, 0] = False
        task, lines = setup(y, m, y * 0, 'cross')
        pred = task.markers.copy()
        pred[0, 0, 1] = 2
        pred[0, 0, 2] = 1
        stats = measure(y, task, lines, pred, None)
        self.assertEqual(stats['off_plane_reference'], 80)
        self.assertEqual(stats['eligible'], 79)
        self.assertEqual(stats['unmarked_id'], 1)
        self.assertEqual(stats['right'], 1)
        self.assertEqual(stats['wrong'], 1)
        self.assertEqual(stats['unknown'], 77)
        self.assertEqual(stats['edges'], 2)
        rec = combine([{'example': dict(**stats, seconds=1.)}], 'example')
        self.assertAlmostEqual(rec['mean_accuracy'], 1 / 79)

    def test_input_errors(self):
        m = np.ones((5, 7, 9), bool)
        s = np.ones(m.shape, np.uint16)
        for mask, seed, guide in [(m, s*0, None), (m * 2, s, None), (m, s[1:], None),
                                  (m, s, np.full(m.shape, np.nan)), (~m, s, s), (m, s, s[:, :, 1:]),
                                  (m, -s.astype(int), None), (m, s.astype(int)*65536, None)]:
            with self.assertRaises(ValueError):
                split(mask, seed, guide)

