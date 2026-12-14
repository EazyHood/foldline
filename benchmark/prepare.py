"""Fetch only the official foreground masks that match an authorized local release.

Run this utility only after accepting the Vesuvius data terms.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import nrrd
import requests

from .source import BASE, checked, entries


def checked_url(reply, start):
    reply.raise_for_status()
    address = urlsplit(reply.url)
    if address.netloc != 'dl.ash2txt.org' or not reply.url.startswith(start):
        raise ValueError('Unexpected source')


def pull(folder, split):
    """Keep each NRRD local. An interrupted write cannot replace a verified file."""
    dest = folder / 'semantic'
    dest.mkdir(exist_ok=True)
    start = BASE + 'semantic-labels/'
    digest = hashlib.sha256()
    count = 0
    missing = 0
    with requests.Session() as http, checked(folder) as zf:
        listing = http.get(start, timeout=45)
        checked_url(listing, start)
        available = set(re.findall(r'href="(\d+_\d+_\d+)/"', listing.text))
        if not available:
            raise ValueError('Directory listing changed')
        keys = entries(zf, split)
        for key in keys:
            if key not in available:
                missing += 1
                continue
            path = dest / (key + '_mask.nrrd')
            if not path.exists():
                url = start + key + '/' + path.name
                for attempt in range(4):
                    try:
                        response = http.get(url, timeout=(20, 90))
                        checked_url(response, start)
                        if not response.content.startswith(b'NRRD') or len(response.content) > 36_000_000:
                            raise ValueError('Unexpected NRRD payload')
                        tmp = path.with_suffix('.part')
                        tmp.write_bytes(response.content)
                        validate(tmp)
                        os.replace(tmp, path)
                        break
                    except requests.RequestException:
                        if attempt == 3:
                            raise
                        time.sleep(3 * (attempt + 1))
            validate(path)
            digest.update(hashlib.sha256(path.read_bytes()).digest())
            count += 1
            if count % 10 == 0:
                print('Verified', count, 'files', flush=True)
    if (count, missing) != ((25, 0) if split == 'reserved' else (49, 6)):
        raise ValueError('Upstream data coverage changed. Do not compare this run.')
    print(split, 'matched', count, 'missing', missing, 'bundle SHA-256', digest.hexdigest())


def validate(path):
    head = nrrd.read_header(str(path))
    if tuple(head['sizes']) != (256, 256, 256) or 'data file' in head:
        raise ValueError('Expected a self-contained 256-cube')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('split', choices=['development', 'reserved'])
    args = ap.parse_args()
    pull(args.folder, args.split)

