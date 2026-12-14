"""Read the Scroll 1 release directly from its licensed ZIP file."""
import hashlib
from io import BytesIO
from pathlib import Path
import re
import zipfile

import nrrd

DIGEST = '729e4f54f637b8930b28c9c8c7673969c66160dceeb52dafafe6d5355f161b8a'
ARCHIVE = 'instance-labels-harmonized.zip'
BASE = 'https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumetric-instance-labels/'


def held(key):
    return 1744 <= int(key.split('_')[0]) <= 2256


def entries(zf, split):
    if split not in {'development', 'reserved'}:
        raise ValueError('Unknown split')
    result = {}
    for name in zf.namelist():
        found = re.fullmatch(r'(\d+_\d+_\d+)_mask\.nrrd', Path(name).name)
        if not found or name.startswith('__MACOSX'):
            continue
        key = found[1]
        if held(key) == (split == 'reserved'):
            if key in result:
                raise ValueError('Duplicate cube')
            result[key] = name
    if len(result) != (25 if split == 'reserved' else 55):
        raise ValueError('Expected the published 80-cube release')
    return dict(sorted(result.items()))


def checked(folder):
    p = Path(folder) / ARCHIVE
    with p.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Different instance archive, benchmark would change')
    return zipfile.ZipFile(p)


def read(zf, path):
    with BytesIO(zf.read(path)) as f:
        header = nrrd.read_header(f)
        return nrrd.read_data(header, f, index_order='C')

