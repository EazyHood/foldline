"""The conservative export must never remove evidence from the expert."""
import unittest
import numpy as np
from foldline.guard import inspection, touching


class Guard(unittest.TestCase):
    def test_diagonals_and_edges(self):
        y = np.zeros((7, 9, 11), 'u2')
        y[0, 1, -1] = 2
        y[0, 2, 0] = 3
        y[-1, 1, -1] = 4
        y[-2, 2, -1] = 1
        self.assertFalse(touching(y, y != 0).any())
        y[0, 2, 1] = 7
        self.assertEqual(int(touching(y, y != 0).sum()), 2)
        for axis in range(3):
            q = np.swapaxes(y, axis, 2)
            self.assertEqual(int(touching(q, q != 0).sum()), 2)

    def test_contact_band_and_priorities(self):
        y = np.ones((6, 7, 15), 'u2')
        y[:, :, 6:] = 12
        p = np.zeros_like(y, 'u1')
        p[4, 0, 10] = 175
        p[4, 0, 11] = 174
        y[4, 0, 4] = 0
        p[4, 0, 4] = 255
        s = np.zeros_like(y)
        s[4, 0, 5] = 1
        mask = inspection(y, p, s)
        expect = np.zeros_like(mask)
        expect[:, :, 3:9] = True
        expect[4, 0, 10] = True
        expect[4, 0, 4:6] = False
        np.testing.assert_array_equal(mask, expect)
        with self.assertRaises(ValueError):
            inspection(y, p[1:], s)
