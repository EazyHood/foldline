"""Analytic phantom. No real scan, tracing or text data are involved."""
import numpy as np
from scipy import ndimage as ndi


def example(shape=(96, 128, 144)):
    """Three oblique curved layers and two narrow contacts in a synthetic segmentation."""
    z, y, x = np.ogrid[0:shape[0], 0:shape[1], 0:shape[2]]
    u, v = z / shape[0], y / shape[1]
    offset = (.28 + .23 * (u - .5) + .045 * np.sin(8 * u + 3 * v)
              + .08 * np.cos(4 * v + 1.3 * u))
    step = .185 - .096 * np.exp(-((u-.39)**2 + (v-.54)**2) / .016)
    dist = np.stack([np.abs(x - (offset + j * step) * shape[2]) for j in range(3)])
    nearest = np.argmin(dist, axis=0)
    depth = np.min(dist, axis=0)
    true_support = depth < shape[2] * .032
    coord = (x / shape[2] - offset) / step
    defects = ((np.abs(u-.39) < .106) & (np.abs(v-.54) < .078) & (coord > 0) & (coord < 1))
    defects |= ((np.abs(u-.85) < .081) & (np.abs(v-.49) < .036) & (coord > 1) & (coord < 2))
    mask = true_support | defects
    ids = np.array([17, 41, 83], dtype=np.uint16)[nearest]
    truth = np.where(true_support, ids, np.uint16(0))
    signal = 35. + 155. * ndi.gaussian_filter(true_support.astype('f4'), 1.35)
    signal += np.random.default_rng(7401).normal(0., 10., mask.shape)
    guide = np.clip(np.rint(signal), 0, 255).astype(np.uint8)
    marks = np.zeros_like(truth)
    marks[shape[0]//2] = truth[shape[0]//2]
    return mask, marks, guide, truth

