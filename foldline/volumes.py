"""Trusted local 3-D Zarr v2 arrays and self-contained NRRDs, in ZYX order."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import tempfile

import nrrd
import numpy as np
import zarr


def roi_shape(shape):
    if len(shape) != 3 or min(shape) < 3 or max(shape) > 4096 or math.prod(shape) > 2**25:
        raise ValueError('Select a 3-D ROI up to 33,554,432 voxels and side lengths 3..4096.')
    return tuple(map(int, shape))


def frame(header):
    """Translate known spatial fields to a JSON-compatible physical XYZ frame."""
    out = {}
    if 'space' in header:
        out['space'] = str(header['space'])
    if 'space units' in header:
        units = [str(v) for v in header['space units']]
        if len(units) != 3 or len(set(units)) != 1:
            raise ValueError('Use the same physical units on three axes.')
        out['space units'] = units
    if 'space origin' in header:
        origin = np.asarray(header['space origin'], dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('Expected three finite world coordinates for space origin.')
        out['space origin'] = origin.tolist()
    if 'space directions' in header:
        directions = np.asarray(header['space directions'], dtype=float)
    elif 'spacings' in header:
        spacing = np.asarray(header['spacings'], dtype=float)
        if spacing.shape != (3,) or np.any(spacing <= 0):
            raise ValueError('Expected three positive spacings.')
        directions = np.diag(spacing)
    else:
        return out
    if directions.shape != (3, 3) or not np.isfinite(directions).all():
        raise ValueError('Expected a 3D scalar grid.')
    gram = directions @ directions.T
    if gram[0, 0] <= 0 or not np.allclose(gram / gram[0, 0], np.eye(3), rtol=1e-5, atol=1e-6):
        raise ValueError('Resample to a common orthogonal isotropic grid first.')
    out['space directions'] = directions.tolist()
    return out


def merge(meta, other):
    for key, value in other.items():
        if key in meta:
            if key in ('space', 'space units'):
                same = meta[key] == value
            else:
                same = np.allclose(meta[key], value, atol=1e-7, rtol=1e-9)
            if not same:
                raise ValueError('Inconsistent spatial metadata for ' + key)
        meta[key] = value


@dataclass
class Source:
    path: Path
    full: tuple
    meta: dict
    array: object = None
    offset: tuple | None = None

    @classmethod
    def open(cls, path):
        path = Path(path)
        if path.is_dir() and (path / '.zarray').is_file():
            a = zarr.open_array(str(path), mode='r')
            axes = a.attrs.get('_ARRAY_DIMENSIONS')
            if a.ndim != 3 or (axes is not None and list(axes) != ['z', 'y', 'x']):
                raise ValueError('Select a single scalar 3-D ZYX array level.')
            if a.dtype.kind not in 'buif' or a.dtype.itemsize > 8:
                raise ValueError('Unsupported scalar dtype in Zarr.')
            off = a.attrs.get('foldline_offset_zyx')
            if off is not None:
                if len(off) != 3 or any(type(i) is not int or i < 0 for i in off):
                    raise ValueError('Invalid array offset.')
                off = tuple(off)
            return cls(path, tuple(a.shape), frame(a.attrs.get('foldline_frame', {})), a, off)
        if path.suffix.lower() != '.nrrd' or not path.is_file():
            raise ValueError('Use a local .nrrd file or the array directory of a Zarr v2 level.')
        h = nrrd.read_header(str(path))
        if 'data file' in h or 'datafile' in h or h['dimension'] != 3:
            raise ValueError('Use a self-contained scalar 3-D NRRD.')
        shape = tuple(map(int, reversed(h['sizes'])))
        if math.prod(shape) > 2**25:
            raise ValueError('Large NRRD would load in full. Convert it to chunked Zarr first.')
        return cls(path, shape, frame(h))

    def view(self, origin, shape):
        bounds = tuple(slice(i, i + n) for i, n in zip(origin, shape))
        if self.array is not None:
            data = self.array[bounds]
        else:
            data = nrrd.read(str(self.path), index_order='C')[0][bounds]
        if data.shape != shape:
            raise ValueError('Volume changed or the ROI could not be read.')
        return np.ascontiguousarray(data)

    def crop(self, origin):
        meta = self.meta.copy()
        if any(origin) and 'space origin' in meta:
            if 'space directions' not in meta:
                raise ValueError('Cannot move a physical origin without directions or spacing.')
            meta['space origin'] = (np.asarray(meta['space origin']) +
                                    np.asarray(origin[::-1]) @ meta['space directions']).tolist()
        return meta


@dataclass
class Block:
    mask: np.ndarray
    seeds: np.ndarray
    guide: np.ndarray | None
    surface: np.ndarray | None
    offset: tuple
    meta: dict


def load(mask, seeds=None, guide=None, surface=None, origin=None, shape=None, roi_seeds=False):
    base = Source.open(mask)
    origin = (0, 0, 0) if origin is None else tuple(origin)
    shape = roi_shape(base.full if shape is None else tuple(shape))
    if len(origin) != 3 or min(origin) < 0 or any(i+n > v for i, n, v in zip(origin, shape, base.full)):
        raise ValueError('Requested crop falls outside the source grid.')
    base_offset = base.offset or (0, 0, 0)
    offset = tuple(i + j for i, j in zip(base_offset, origin))
    meta = base.crop(origin)

    def other(path, local=False):
        item = Source.open(path)
        if item.full != (shape if local else base.full):
            raise ValueError('Mismatched grids. Use --roi-seeds only for a cropped marker file.')
        if item.offset is not None and item.offset != (offset if local else base_offset):
            raise ValueError('The ZYX origins differ.')
        start = (0, 0, 0) if local else origin
        merge(meta, item.crop(start))
        return item.view(start, shape)

    m = base.view(origin, shape)
    if m.dtype.kind not in 'bui' or m.min() < 0 or m.max() > 1 or not np.any(m):
        raise ValueError('Provide a nonempty integer 0/1 mask.')
    m = m.astype(bool, copy=False)
    marks = other(seeds, roi_seeds) if seeds else np.zeros(shape, np.uint16)
    if marks.dtype.kind not in 'iu' or marks.min() < 0 or marks.max() > 65535 or np.any(marks[~m]):
        raise ValueError('Expected integer markers 1..65535 on foreground. Use 0 elsewhere.')
    ct = other(guide) if guide else None
    if ct is not None and (ct.dtype.kind not in 'buif' or not np.isfinite(ct).all() or
                           float(ct.max()) > 1e12 or float(ct.min()) < -1e12):
        raise ValueError('The guide must contain registered finite scalar values in ±1e12.')
    pred = other(surface) if surface else None
    if pred is not None and (pred.dtype.kind not in 'bui' or pred.min() < 0 or pred.max() > 1):
        raise ValueError('Use an integer 0/1 surface prediction in the mask grid.')
    return Block(m, marks.astype(np.uint16, copy=False), ct, pred, offset, meta)


def write(dest, name, values, fmt, block):
    path = dest / (name + '.' + fmt)
    if fmt == 'nrrd':
        h = dict(block.meta)
        if h and 'space' not in h:
            h['space dimension'] = 3
        nrrd.write(str(path), values, header=h, index_order='C', compression_level=4)
    elif fmt == 'zarr':
        a = zarr.open_array(str(path), mode='w-', shape=values.shape, dtype=values.dtype,
                            chunks=tuple(min(64, size) for size in values.shape))
        a[:] = values
        a.attrs.update({'_ARRAY_DIMENSIONS': ['z', 'y', 'x'],
                        'foldline_frame': block.meta, 'foldline_offset_zyx': list(block.offset)})
    else:
        raise ValueError('Unknown output format.')
    return path.name


def fresh(path, inputs=()):
    target = Path(path).resolve()
    if target.exists() or Path(path).is_symlink():
        raise FileExistsError('Choose a new output directory. Refusing to replace an existing path.')
    for p in inputs:
        if p and target.is_relative_to(Path(p).resolve()):
            raise ValueError('Choose output outside the input arrays.')
    return target


@contextmanager
def destination(target):
    """Publish the directory only once every output has been written."""
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.foldline-', dir=target.parent))
    try:
        yield staging
        if target.exists():
            raise FileExistsError('Output path appeared during processing.')
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n',
                    encoding='utf-8')
