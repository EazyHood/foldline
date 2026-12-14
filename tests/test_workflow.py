"""Round trips on synthetic inputs, including cross-format crops and edit replay."""
import base64
import gzip
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import nrrd
import numpy as np
import zarr

from foldline.cli import run
from foldline.core import split
from foldline.review import edited, identity, queue
from foldline.volumes import Block, Source, destination, fresh, load, write


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        m = np.zeros((19, 21, 31), bool)
        m[:, :, 8:11] = True
        m[:, :, 18:21] = True
        m[8, 8, 11:18] = True
        y = np.zeros(m.shape, 'u2')
        y[6, 6, 9] = 65535
        y[6, 7, 19] = 12
        g = m.astype('u1')*137
        g[8, 8, 11:18] = 24
        s = np.zeros(m.shape, 'u1')
        s[:, :, 9::10] = 1
        self.meta = {'space': 'left-posterior-superior', 'space origin': [2., 5., 9.],
                     'space directions': [[0., -2., 0.], [2., 0., 0.], [0., 0., 2.]]}
        self.blk = Block(m, y, g, s, (0, 0, 0), self.meta)
        self.args = []
        for fmt in ['nrrd', 'zarr']:
            for name, values in [('m', m.astype('u1')), ('s', y), ('g', g), ('p', s)]:
                write(self.d, name, values, fmt, self.blk)

    def call(self, *args):
        with redirect_stdout(io.StringIO()):
            return run(['split', *(str(self.d / a) if type(a) is str and
                                    not a.startswith('--') and a not in ('nrrd', 'zarr')
                                    else str(a) for a in args)])

    def read(self, sub, key, fmt):
        v = Source.open(self.d / sub / (key + '.' + fmt))
        return v.view((0, 0, 0), v.full)

    def test_interchange_and_surface(self):
        expected = split(self.blk.mask, self.blk.seeds, self.blk.guide)
        for i, o in [('nrrd', 'zarr'), ('zarr', 'nrrd')]:
            info = self.call('m.'+i, o+'-output', '--seeds', 's.'+o, '--guide', 'g.'+i,
                             '--surface', 'p.'+o, '--keep', 65535, '--format', o)
            self.assertEqual(info['assigned']+info['unassigned'], np.count_nonzero(self.blk.mask))
            for k, a in [('labels', expected.labels), ('review', expected.review),
                         ('markers', self.blk.seeds), ('sheet', expected.labels == 65535),
                         ('surface', (expected.labels == 65535) & (self.blk.surface > 0))]:
                np.testing.assert_array_equal(self.read(o+'-output', k, o), a)
                self.assertEqual(Source.open(self.d / (o+'-output') / (k+'.'+o)).meta, self.meta)

    def test_guarded_export(self):
        for fmt in ('zarr', 'nrrd'):
            dest = 'checked-' + fmt
            info = self.call('m.nrrd', dest, '--seeds', 's.zarr', '--guide', 'g.nrrd',
                             '--surface', 'p.nrrd', '--keep', 65535, '--format', fmt,
                             '--guard', '--desk')
            self.assertGreater(info['withheld'], 0)
            guard = self.read(dest, 'inspect', fmt).astype(bool)
            self.assertEqual(info['withheld'], int(guard.sum()))
            self.assertFalse(guard[self.blk.seeds != 0].any())
            for original, cautious in [('labels', 'guarded'), ('sheet', 'guarded-sheet'),
                                       ('surface', 'guarded-surface')]:
                raw = self.read(dest, original, fmt)
                np.testing.assert_array_equal(self.read(dest, cautious, fmt), np.where(guard, 0, raw))
            for t in info['targets']:
                if t['kind'] == 'withheld':
                    self.assertTrue(guard[tuple(t['local_zyx'])])
            html = (self.d / dest / 'review.html').read_text(encoding='utf-8')
            self.assertIn('id="data-inspect"', html)
        with self.assertRaises(ValueError):
            self.call('m.zarr', 'empty', '--guard', '--desk')
        self.assertFalse((self.d / 'empty').exists())

    def test_registered_local_crop(self):
        info = self.call('m.zarr', 'part', '--seeds', 's.nrrd', '--guide', 'g.zarr',
                         '--origin', 3, 4, 5, '--shape', 12, 13, 19)
        self.assertEqual(info['physical_frame_xyz']['space origin'], [10., -5., 15.])
        self.assertEqual(info['offset_zyx'], (3, 4, 5))
        self.assertEqual(self.read('part', 'labels', 'zarr').shape, (12, 13, 19))
        info2 = self.call('m.zarr', 'again', '--seeds', 'part/markers.zarr', '--roi-seeds',
                          '--guide', 'g.zarr', '--origin', 3, 4, 5, '--shape', 12, 13, 19)
        self.assertEqual(info, info2)
        for more in [[], ['--roi-seeds']]:
            with self.assertRaises(ValueError):
                self.call('m.zarr', 'other', '--seeds', 'part/markers.zarr', *more,
                          '--origin', 4, 4, 5, '--shape', 12, 13, 19)
            self.assertFalse((self.d / 'other').exists())

    def test_large_zarr_window(self):
        p = self.d / 'huge.zarr' / '0'
        root = zarr.open_array(str(p), mode='w-', shape=(30000, 30000, 30000),
                               dtype='u1', chunks=(16, 16, 16))
        root[1200:1219, 1300:1321, 1400:1431] = self.blk.mask.astype('u1')
        with self.assertRaises(ValueError):
            load(p)
        block = load(p, origin=(1200,1300,1400), shape=self.blk.mask.shape)
        np.testing.assert_array_equal(block.mask, self.blk.mask)

    def test_desk_and_first_and_second_pass(self):
        info = self.call('m.zarr', 'start', '--guide', 'g.nrrd', '--desk')
        self.assertEqual(info['stage'], 'place marks')
        html = (self.d/'start'/'review.html').read_text(encoding='utf-8')
        self.assertNotIn('http:', html)
        self.assertNotIn('https:', html)
        self.assertNotIn('<!--VOLUME-->', html)
        match = re.search(r'id="data-mask"[^>]*>([^<]+)</script>', html)
        self.assertEqual(gzip.decompress(base64.b64decode(match[1])), self.blk.mask.tobytes())
        def edit(run_info, index, label):
            (self.d/'trace.json').write_text(json.dumps(dict(input=run_info['input_sha256'],
                format='foldline.trace.1', marks=[[index, label]])))
        i = int(np.flatnonzero(self.blk.mask)[0])
        edit(info, i, 28)
        r = self.call('m.zarr', 'one', '--guide', 'g.nrrd', '--edits', 'trace.json', '--desk')
        self.assertNotEqual(r['input_sha256'], info['input_sha256'])
        self.assertEqual(self.read('one', 'labels', 'zarr').flat[i], 28)
        j = int(np.flatnonzero(self.blk.mask)[-1])
        edit(r, j, 39)
        self.call('m.zarr', 'two', '--guide', 'g.nrrd', '--edits', 'trace.json',
                  '--seeds', 'one/markers.zarr', '--desk')
        pred = self.read('two', 'labels', 'zarr')
        self.assertEqual((pred.flat[i], pred.flat[j]), (28, 39))
        with self.assertRaises(ValueError):
            self.call('m.zarr', 'stale', '--guide', 'g.nrrd', '--edits', 'trace.json')

    def test_reject_malformed_traces(self):
        b = self.blk
        key = identity(b)
        old = int(np.flatnonzero(b.seeds)[0])
        on = int(np.flatnonzero(b.mask)[0])
        f = self.d / 'edit.json'
        for marks in [[], [[True,1]], [[old,3]], [[0,1]], [[on,0]], [[-1,2]], [[b.mask.size,2]],
                      [[on,1],[on,1]], [[on,65536]], [[on,4.2]], ['bad']]:
            f.write_text(json.dumps(dict(format='foldline.trace.1',input=key,marks=marks)))
            with self.assertRaises(ValueError):
                edited(b, f)
        f.write_text(json.dumps(dict(format='foldline.trace.1',input=key,marks=[[on,5]])))
        b.guide.flat[0] += 1
        with self.assertRaises(ValueError):
            edited(b, f)

    def test_failed_runs_keep_existing_files(self):
        with self.assertRaises(FileExistsError):
            fresh(self.d)
        with self.assertRaises(ValueError):
            fresh(self.d/'m.zarr'/'output', [self.d/'m.zarr'])
        with self.assertRaises(OSError):
            with destination(self.d/'failed') as d:
                (d/'partial').touch()
                raise OSError('Simulated partial output')
        self.assertFalse((self.d / 'failed').exists())
        self.assertFalse(list(self.d.glob('.foldline-*')))
        with self.assertRaises(FileExistsError):
            self.call('m.nrrd', 's.zarr', '--seeds', 's.zarr')
        with patch('foldline.cli.write', side_effect=OSError('Full disk')):
            with self.assertRaises(OSError):
                self.call('m.nrrd', 'partial', '--seeds', 's.nrrd')
        self.assertFalse((self.d/'partial').exists())

    def test_inconsistent_headers(self):
        p = self.d/'s.zarr'
        a = zarr.open_array(str(p), mode='r+')
        for attrs in [{'_ARRAY_DIMENSIONS':['x','y','z']},
                      {'foldline_frame':{'space origin':[3,5,9]}},
                      {'foldline_frame':{'spacings':[1,1,2]}},
                      {'foldline_frame':{'space units':['mm','mm','cm']}}]:
            a.attrs.clear()
            a.attrs.update(attrs)
            with self.assertRaises(ValueError):
                load(self.d/'m.nrrd', p)
        with self.assertRaises(ValueError):
            load(self.d/'m.nrrd', origin=(1,0,0))
        with self.assertRaises(ValueError):
            load(self.d/'m.nrrd', surface=self.d/'g.nrrd')
        with self.assertRaises(ValueError):
            self.call('m.zarr','bad','--seeds','s.nrrd','--surface','p.nrrd')
        with self.assertRaises(ValueError):
            self.call('m.zarr','bad','--seeds','s.nrrd','--keep',13)

    def test_tile_targets(self):
        x = np.zeros((49, 52, 40), 'u1')
        x[0, 0, 0] = 174
        x[2:5, 3, 5] = 175
        x[30:38, 49, 0] = 253
        x[48, 51, 39] = 255
        tasks = queue(x)
        self.assertEqual([q['voxels'] for q in tasks], [8, 3, 1])
        self.assertEqual([int(x[tuple(q['local_zyx'])]) for q in tasks], [253, 175, 255])
        self.assertEqual([q['voxels'] for q in queue(x, limit=1)], [8, 1])
