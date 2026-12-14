"""Render the interactive, entirely synthetic comparison distributed with the repo."""
from pathlib import Path
from tempfile import TemporaryDirectory

from foldline.cli import package
from foldline.example import example
from foldline.volumes import Block
from .baselines import geodesic


def render(path):
    m, s, g, truth = example()
    baseline = geodesic(m, s, 26)
    block = Block(m, s, g, None, (0, 0, 0), {})
    with TemporaryDirectory() as folder:
        temp = Path(folder)
        info = package(temp, block, 'nrrd', 41, True, truth, baseline, guard=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((temp / 'review.html').read_bytes())
        print('Synthetic', info['synthetic'])


if __name__ == '__main__':
    render(Path('docs') / 'index.html')
