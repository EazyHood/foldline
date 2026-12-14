"""Make a separate conservative export for review. Never alter the fitted IDs."""
import numpy as np
from scipy.ndimage import maximum_filter


def touching(labels, eligible):
    """Mark both endpoints of a face that changes ID inside eligible foreground."""
    endpoints = np.zeros_like(labels, dtype=bool)
    for axis in range(3):
        a = np.swapaxes(labels, 0, axis)
        v = np.swapaxes(eligible, 0, axis)
        target = np.swapaxes(endpoints, 0, axis)
        cut = (a[1:] != a[:-1]) & v[1:] & v[:-1]
        target[1:] |= cut
        target[:-1] |= cut
    return endpoints


def inspection(labels, priority, markers):
    """Include a two-voxel box radius around transitions as well as close races."""
    if not (labels.shape == priority.shape == markers.shape and labels.ndim == 3):
        raise ValueError('Expected matching three-dimensional arrays.')
    assigned = labels != 0
    edge = touching(labels, assigned)
    band = maximum_filter(edge, size=5, mode='constant', cval=0)
    band |= (priority >= 175) & (priority < 255)
    band &= assigned
    band &= markers == 0
    return band

