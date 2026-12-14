# Foldline

**Trace one cut. Keep a sheet separate through the next.**

Foldline is a local editor and CPU solver for separating individual sheets inside a binary 3D foreground. A proofreader gives the same sheet the same integer on a few slices. Foldline follows the orientation of the scan, leaves unsupported regions open and exports both an instance volume and a single sheet for further tracing.

[Open the synthetic example](https://eazyhood.github.io/foldline/) · [Evaluation](EVALUATION.md) · [Frozen protocol](PROTOCOL.md) · [MIT license](LICENSE)

[![Three synthetic sheets in the local editor. The white horizontal marks are fixed input labels.](docs/example.jpg)](https://eazyhood.github.io/foldline/)

## Try one failure in 30 seconds

Open the [example](https://eazyhood.github.io/foldline/) and leave the cursor at **Z 36, Y 64, X 36**. Three analytic sheets bend together. Two bridges have deliberately been added to the mask. Choose **Distance**. At the crosshair, shortest-path propagation gives the middle sheet ID 17, the ID of its neighbor. Select **Foldline**, then **Reference**. Both show ID 41. Drag the slice slider or enlarge a perpendicular view to see where the error starts. **Next review target** goes directly to a contested region.

The example is entirely synthetic. Download [the single HTML file](docs/index.html) and open it offline in a current desktop browser if preferred. The [generator](benchmark/demo.py) uses the same 26-neighbor control as the real evaluation. All views in this web example are precomputed. New marks are applied by the local command below.

## Evidence on a real scan

On 25 reserved blocks of **PHercParis4, Scroll 1, from EduceLab-Scrolls**, with three simulated orthogonal traces per block, mean off-plane ID accuracy on annotated foreground present in the upstream mask rose from **86.14% to 96.25%**. The comparison uses the same marks and foreground for full-resolution 26-neighbor shortest paths and the CT-guided split. All 25 blocks improved. The mask covered 77.29% of the off-plane annotated volume. The split recovered 74.22% of that full reference volume with the correct ID.

**Contacts are still hard.** On the exact pair of adjacent voxels where IDs change, the primary split got both sides right on only **10.23%** of the 985,229 tested faces, up from 3.87%. Treat those regions as manual work. In the primary run, reviewing 11.71% of assigned evaluation voxels would have included 70.37% of the incorrect assignments. This measures error concentration, without any timing claim.

The apparent separation in the editor is a proposal for a proofreader. A very confident assignment can still be wrong. Closely touching faces are particularly difficult. The input foreground can omit large parts of sheets. The evaluation counts these separately and measures exact errors on either side of the joins. See [all denominators, controls and limitations](EVALUATION.md).

## Install and take a first pass

Use a fresh CPython 3.11 environment. From a checkout run the following. The first run compiles a handful of CPU kernels. No GPU, account, cloud service or scroll data are needed for the example.

```sh
python -m pip install .
python -m foldline example practice --format nrrd
```

Open `practice/review.html`. Select sheet **41**, choose **Mark** and click the large section on the middle sheet at the starting crosshair. Or focus the large view and press Space. Existing marks stay locked. **Undo** and **Redo** apply to whole strokes. **Save marks** downloads a small JSON file. Save it as `correction.json` in the working directory. Run the next command to apply it.

```sh
python -m foldline split practice/mask.nrrd second --seeds practice/markers.nrrd --guide practice/guide.nrrd --edits correction.json --keep 41 --desk
```

Open `second/review.html`. The new mark is now white and locked. Use `second/markers.zarr` as the next `--seeds` if continuing. Always choose a new output directory. The practice example also works with Zarr as its input format. The live example uses identical synthetic input values.

## Use your own crop

1. Supply registered, isotropic, scalar 3D arrays. A local Zarr v2 level may be a huge array. The reader slices it before materializing the crop. Give the path to the array itself, for example `volume.zarr/0`. For NRRD use a self-contained `.nrrd` file up to the block size limit.
2. Start from a binary mask. The guide is optional but recommended. If it is missing or constant, orientation comes from the mask. With no initial markers, use `--desk` to create an empty tracing session. A single ID cannot separate two layers.
3. Paint an ID on each sheet to be distinguished. Reuse the same ID on that sheet across cuts. A disconnected fragment needs a marker on the fragment itself. Mark only voxels on the foreground. Save the JSON locally. Use the same source files and crop to apply it.
4. Check every join in orthogonal views. Look at the proposed split, the mask and the scan. Paint short corrections on either side of a mistake. Keep iterations separate. To withdraw a bad stroke that was already applied, go back to its parent marker volume.

```sh
python -m foldline split papyrus.zarr/0 first --guide ct.zarr/0 --origin 256 512 768 --shape 256 256 256 --desk
python -m foldline split papyrus.zarr/0 second-pass --guide ct.zarr/0 --origin 256 512 768 --shape 256 256 256 --edits first-strokes.json --keep 12 --desk
python -m foldline split papyrus.zarr/0 third-pass --guide ct.zarr/0 --origin 256 512 768 --shape 256 256 256 --seeds second-pass/markers.zarr --roi-seeds --edits more-strokes.json --keep 12 --surface recto.zarr/0 --desk
```

The last line assumes you saved new strokes from the second pass, marked ID 12 and have an aligned binary surface prediction. `--surface` only intersects that prediction with the selected instance. A surface outside the mask cannot be recovered by intersection. Empty surface results trigger a warning. The result is a candidate input to a later tracing step. No sheet is flattened or converted into a mesh here.

## Hold uncertain regions for inspection

Add `--guard` to the split command when a false join would be costly. This exports a second set of files alongside the full result. In the example below, compare the two single-sheet outputs before using either one.

```sh
python -m foldline split practice/mask.nrrd cautious --seeds practice/markers.nrrd --guide practice/guide.nrrd --keep 41 --guard --desk
```

Open **Review**. Orange marks close races. Lilac adds a two-voxel band on each side of detected joins. Pink stays unresolved. White marks are locked. The guarded copy sets every orange or lilac assignment to zero, protecting the original marks. **Foldline** always shows the full proposal, so you can decide where to add marks. Return to the full copy when inspecting the withheld areas. Follow the same correction loop described above.

The rule takes every face between distinct nonzero IDs and expands the two endpoints by a box of radius two in Z, Y and X. It adds these locations to the existing priority queue at 175, within assigned unmarked foreground only. It can leave holes, split a good sheet into pieces or miss a bridge where there is no competing ID. Use the guarded output for selection and the inspection mask to find possible joins. Neither is a repaired continuous surface. We introduced this option **after** the reserved run. See its [separate development study](EVALUATION.md#inspection-study).

## Use the Python function

```python
import numpy as np
from foldline import split
from foldline.example import example

mask, marks, scan, _ = example()
result = split(mask, marks, scan)
selected = result.labels == 41
unresolved = result.review == 255
inspect = (result.review >= 175) & ~unresolved
assert np.array_equal(result.labels[marks != 0], marks[marks != 0])
```

**Axis and frame contract.** NumPy arrays and arguments use zero-based Z, Y, X. NRRD files use the common X-fastest storage order. Both directions of I/O specify `index_order="C"`. `--origin` is relative to the source, and `--shape` is depth, height, width. All full grids must agree. Use `--roi-seeds` only when the supplied markers already have the crop's shape. The Python solver takes sides of 3 to 4,096 voxels up to 33,554,432 voxels in total. The optional viewer limits sides to 1,024. Start with 128³ or 256³. The desktop browser needs a recent gzip-capable DecompressionStream implementation and a little-endian machine.

A declared Zarr `_ARRAY_DIMENSIONS` must be `["z","y","x"]`. The loader checks overlapping NRRD physical metadata, Foldline Zarr offsets and frames when present. It does not infer registration from missing fields, parse OME multiscale transformations or choose a resolution. Verify axis order, crop offsets and voxel spacing before combining sources. Cropped NRRDs retain known directions and shift a known origin. Zarr exports record `foldline_frame` and `foldline_offset_zyx` as array attributes. Keep `summary.json` with all exports, especially a cropped NRRD without physical metadata.

## Files in each new run

| File stem | Meaning |
|---|---|
| `markers` | uint16 sparse input with accepted edits. Zero means no mark. Positive integers 1 to 65535 identify sheets. |
| `labels` | uint16 proposal on the input support. Zero elsewhere or unresolved. |
| `review` | uint8 priority. Zero excludes background and fixed marks. Scores 1–254 rank competition between different IDs. 255 marks unresolved foreground. |
| `sheet` | uint8 0/1 mask of the ID passed to `--keep`. |
| `inspect`, `guarded` | With `--guard`, a uint8 inspection mask and a second uint16 label volume with those voxels withheld. |
| `guarded-sheet`, `guarded-surface` | Guarded copies of `sheet` and `surface` when requested. |
| `surface` | Optional uint8 intersection of `sheet` and the supplied binary surface. |
| `summary.json` | Shape, offset, frame, counts, input fingerprint and local ZYX targets. Add the offset for source coordinates. |
| `review.html` | Optional standalone offline editor. The file includes a display copy of the scan and label volumes. Keep it private. |

Use `--format nrrd` for NRRDs. Zarr v2 arrays are the default. An unmarked first pass contains the empty markers, summary and editor only. The viewer stretches contrast for display. The solver uses the original scalar values. Each edit file is tied to the exact mask, marks, scalar field, offset and frame. A change to any of these can invalidate saved marks. The file contains a list of pairs of zero-based C-order flat voxel index and ID. A pass accepts up to 250,000 new markers.

## How propagation works

- Lightly smooth the CT. Sum gradient outer products per 2 × 2 × 2 cell. Integrate those moments over nearby cells. Six iterations estimate the dominant local normal. Its sign is arbitrary.
- Make one anchor at the centroid of each occupied cell. Connect nearby anchors with an 80-offset stencil. A link costs more if it crosses a layer or bends away from the local orientation. A short geometric connection through a bridge can be expensive along the normals.
- Grow the two cheapest fronts from **different** IDs on this shared graph. Only the best two at each anchor can improve either rank farther down a common path. Lift the winner to fine voxels using nearby centers with an extra normal-distance penalty. Copy each original mark exactly. A final six-connected check drops any label absent from its foreground component.
- For the chosen anchor, rank ambiguity by `1 + floor(253 × (1 + best) / (1 + second))`. An absent rival has infinite cost. Cells containing multiple marked IDs flag their unmarked assigned voxels at 254. The cell propagation uses the last mark in ZYX order. In the default viewer, competing assignments at 175 or above and unresolved areas have separate queues. With guarding turned on, the first queue covers all withheld assignments. Each shows up to twelve 24³ tiles with the largest counts. The jump target is a flagged voxel near the coordinate-wise median in its tile.

See [the locked parameters](PROTOCOL.md) and [implementation](foldline/core.py). A short graph link can cross a narrow gap. The final check limits which IDs may appear in a component but does not force a path to remain inside the component. A low review score can arise simply because the correct competing sheet was never marked.

## Reproduce and contribute

Run `python -m pip install -r requirements.txt` and `python -m unittest discover -s tests -v` at the repository root. `python -m benchmark.demo` rebuilds the synthetic comparison. The [evaluation instructions](EVALUATION.md) are separate and require authorized local data. Include a small synthetic fixture when reporting a failure. Please keep real scroll data, predictions, traces and embedded review files off public issue trackers.

Data used in the preparation of the real evaluation were obtained from the **EduceLab-Scrolls** dataset. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. ArXiv [Cs.CV]. https://doi.org/10.48550/arXiv.2304.02084.

The [Vesuvius data terms](https://dl.ash2txt.org/LICENSE.txt) govern the real data separately. This repository contains original code, a synthetic illustration and aggregate geometry results. EazyHood directed this project with help from OpenAI Codex for implementation, evaluation and documentation.
