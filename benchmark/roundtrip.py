"""Compare CLI and API on a local development cube without exporting any volume."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import nrrd
import numpy as np
import zarr

from foldline.cli import run
from foldline.guard import inspection
from .evaluate import read_inputs
from .source import checked, entries
from .tasks import predict, setup


def verify(folder):
    with checked(folder) as zf:
        group = entries(zf, 'development')
        key = next(k for k in group if (folder / 'semantic' / (k + '_mask.nrrd')).is_file())
        truth, mask, guide, _ = read_inputs(folder, zf, key, group[key], 'upstream')
    problem, _ = setup(truth, mask, guide, 'cross')
    del truth
    labels, review = predict(problem, 'guided')
    chosen = int(1+np.argmax(np.bincount(problem.markers.ravel())[1:]))
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch)
        m, g, s = (str(tmp / f) for f in ('mask.zarr', 'scan.zarr', 'marks.nrrd'))
        zarr.open_array(m, mode='w-', shape=mask.shape, dtype='u1', chunks=(64,)*3)[:] = mask
        zarr.open_array(g, mode='w-', shape=mask.shape, dtype=guide.dtype, chunks=(64,)*3)[:] = guide
        nrrd.write(s, problem.markers, index_order='C')
        target = tmp / 'out'
        with redirect_stdout(io.StringIO()):
            info = run(['split', m, str(target), '--seeds', s, '--guide', g,
                        '--keep', str(chosen), '--format', 'zarr', '--guard'])
        band = inspection(labels, review, problem.markers)
        safe = np.where(band, 0, labels)
        for name, expected in [('labels', labels), ('review', review),
                               ('markers', problem.markers), ('sheet', labels == chosen),
                               ('inspect', band), ('guarded', safe),
                               ('guarded-sheet', safe == chosen)]:
            stored = zarr.open_array(str(target / info['files'][name]), mode='r')
            if not np.array_equal(stored[:], expected):
                raise AssertionError(name + ' did not survive the round trip.')
    print('Development round trip passed. Seven arrays checked voxel by voxel.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    verify(ap.parse_args().folder)
