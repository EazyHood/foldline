# Can a sparse trace hold the same sheet ID across a join?

**Scroll 1 · PHercParis4 · EduceLab-Scrolls**
Geometry experiment on 25 reserved 256³ blocks. 14 December 2026.

With three simulated cross-sections marked on each block, orientation-aware propagation identified **96.25%** of the eligible off-plane voxels on average. The same marks and mask gave **86.14%** with 26-neighbor shortest paths. The benefit persisted with two parallel traces. Most of the gain was already present when estimating orientation from just the binary foreground.

**The join itself is a much harder problem.** On the exact face where one ID ends and the next begins, both endpoints were right only 10.23% of the time. A useful starting point for proofreading can still give a poor automatic boundary.

[Method](README.md#how-propagation-works) · [Protocol](PROTOCOL.md) · [Primary results](reports/reserved-main.json) · [Reproduction](#reproduction)

## What was measured

We used the [harmonized volumetric instance release](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumetric-instance-labels/) and its corresponding binary semantic predictions. The release has 80 blocks. All 25 with Z origins from 1744 to 2256 inclusive were reserved together. All had a matching 3D U-Net foreground. Of the remaining 55, 49 had a matching foreground for development. The split, comparison, parameters and endpoints are stored in [the plan](PROTOCOL.md) in commit `431a462`. This local record predates the reserved run and has no external time attestation.

Each central plane at index 128 reveals each positive, in-mask ID on that plane. The same ID is used across planes. Everything else stays hidden from propagation. These traces are simulated and densely labeled within their planes. A person with only a handful of clicks, an omitted layer or inconsistent IDs can have very different results.

**Eligibility and failure accounting**

- Begin with 121,808,615 annotated off-plane voxels. Of these, the semantic mask contains 94,151,878 (77.29%). It misses 27,656,737. No splitter using that mask can recover the missing voxels.
- Score exact ID on the intersection. Count abstentions and IDs without a seed as failures. Do not realign predicted IDs to the labels after inference. The primary score is the mean of the 25 per-block fractions. The pooled score gives each eligible voxel equal weight. ID recall gives equal weight to each nonempty ID within a block.
- The mask also contains 2,190,806 off-plane voxels outside the positive annotation. No ID accuracy is assigned to them. The reported accuracy does not penalize predictions there. It does not measure the precision of a full extracted surface.
- Count a contact once for each face shared by eligible voxels carrying different reference IDs. Check the exact ordered ID pair. A collapse means the same nonzero prediction appeared on both sides. The two percentages need not sum to 100 because a split can have wrong IDs or an endpoint can be unassigned.

## Primary comparison

There were 1,090,392 input marks, 94,151,878 eligible voxels, 317 nonempty ID–block combinations and 985,229 contact faces. Of those eligible voxels, 90,401,233 received the right ID, 3,396,548 the wrong one and 354,097 no ID. 313,048 belonged to an ID with no mark in its block. 0 blocks had an empty evaluation set.

| Method | Mean by block | Pooled | Mean by ID | Contact pairs correct | Same ID across contact | Median sec |
|---|---:|---:|---:|---:|---:|---:|
| Six-neighbor BFS | 87.05% | 86.06% | 76.26% | 3.81% | 95.35% | 0.34 |
| 26-neighbor distance | 86.14% | 84.97% | 75.46% | 3.87% | 95.38% | 1.50 |
| Anchors, no orientation | 84.46% | 83.16% | 73.94% | 3.57% | 95.54% | 7.18 |
| Orientation from mask | 96.07% | 95.83% | 85.95% | 9.91% | 88.65% | 16.79 |
| **Orientation from CT** | 96.25% | 96.02% | 86.07% | 10.23% | 88.43% | 20.47 |

| Compared with | Mean gain, pp | Blocks better / tied / worse | Drop one block, pp | Resampled range, pp |
|---|---:|---:|---:|---:|
| face | +9.20 | 25 / 0 / 0 | +8.80 to +9.50 | +7.49 to +10.87 |
| chamfer | +10.11 | 25 / 0 / 0 | +9.66 to +10.46 | +8.12 to +12.06 |
| flat | +11.79 | 25 / 0 / 0 | +11.28 to +12.21 | +9.54 to +13.97 |
| mask | +0.18 | 17 / 0 / 8 | +0.13 to +0.23 | -0.03 to +0.39 |

Across all 121,808,615 annotated off-plane voxels, including those missing from the input, **74.22%** received the correct ID. The guided result ranged from 92.34% to 98.96% over the 25 blocks. On contacts it recovered 100,838 pairs and collapsed 871,243.

The first two methods propagate directly through foreground neighbors. The flat control uses the compact graph and its lifting step with directional costs disabled. The mask and guided variants change the source of the orientation field. The CT increment over the mask variant is modest. It lost on 8 of 25 blocks. These are comparisons to specified distance controls implemented here. No conclusion about other segmentation tools follows.

**Sensitivity to block mix.** We report differences in percentage points (pp). The drop-one range uses every possible single-block omission. The final column contains the 2.5th and 97.5th percentiles of 10,000 means resampled with replacement from paired block differences, seed 7322. Blocks share a scroll and may be neighbors. These ranges describe this sample and cannot establish transfer to new scrolls.

**Timings.** Prediction wall time on a shared Windows workstation with an Intel Core Ultra 9 275HX. Includes kernel compilation when needed, excludes reading the inputs, rendering, scoring and user interaction. Different conditions ran under different machine loads. The full guided prediction time for the primary run was 543.0 seconds.

### Where to look first

The primary review cutoff was fixed at 175. Among 93,797,781 assigned evaluation voxels, it flagged 10,980,976 (11.71%). This included 2,390,104 of 3,396,548 wrong assignments (70.37%). The wrong-ID rate among flagged assignments was 21.77%. The unresolved 354,097 were queued separately. A priority is a path-cost ratio. It cannot detect every confident mistake.

## Robustness

### Two parallel traces

Replace the cross by two Z planes at 64 and 192. The foreground stays unchanged. The off-plane region changes along with the marked planes. [Aggregate data](reports/reserved-parallel.json)

There were 778,960 input marks, 94,463,310 eligible voxels, 317 nonempty ID–block combinations and 991,131 contact faces. Of those eligible voxels, 87,075,846 received the right ID, 6,234,100 the wrong one and 1,153,364 no ID. 3,461,141 belonged to an ID with no mark in its block. 0 blocks had an empty evaluation set.

| Method | Mean by block | Pooled | Mean by ID | Contact pairs correct | Same ID across contact | Median sec |
|---|---:|---:|---:|---:|---:|---:|
| Six-neighbor BFS | 77.28% | 78.79% | 63.62% | 3.54% | 95.74% | 0.19 |
| 26-neighbor distance | 77.33% | 78.84% | 63.99% | 3.64% | 95.67% | 0.87 |
| **Orientation from CT** | 91.53% | 92.18% | 76.37% | 9.59% | 89.05% | 14.29 |

| Compared with | Mean gain, pp | Blocks better / tied / worse | Drop one block, pp | Resampled range, pp |
|---|---:|---:|---:|---:|
| face | +14.25 | 25 / 0 / 0 | +13.62 to +14.79 | +11.21 to +17.38 |
| chamfer | +14.19 | 25 / 0 / 0 | +13.62 to +14.73 | +11.08 to +17.38 |

### Idealized foreground

Use the binary union of positive reference instances and the original central planes. The solver sees the union but only the marked pixels carry an ID. This isolates a different task with privileged foreground information. Do not interpret this as an achievable upstream mask. [Aggregate data](reports/reserved-oracle.json)

There were 1,413,071 input marks, 121,808,615 eligible voxels, 317 nonempty ID–block combinations and 1,462,091 contact faces. Of those eligible voxels, 116,658,044 received the right ID, 4,874,485 the wrong one and 276,086 no ID. 413,750 belonged to an ID with no mark in its block. 0 blocks had an empty evaluation set.

| Method | Mean by block | Pooled | Mean by ID | Contact pairs correct | Same ID across contact | Median sec |
|---|---:|---:|---:|---:|---:|---:|
| Six-neighbor BFS | 85.63% | 84.78% | 74.82% | 3.76% | 95.45% | 0.24 |
| 26-neighbor distance | 84.79% | 83.88% | 74.13% | 3.72% | 95.53% | 1.14 |
| **Orientation from CT** | 95.97% | 95.77% | 85.72% | 10.63% | 87.97% | 16.39 |

| Compared with | Mean gain, pp | Blocks better / tied / worse | Drop one block, pp | Resampled range, pp |
|---|---:|---:|---:|---:|
| face | +10.35 | 25 / 0 / 0 | +10.01 to +10.70 | +8.55 to +12.08 |
| chamfer | +11.18 | 25 / 0 / 0 | +10.78 to +11.57 | +9.19 to +13.12 |

### Development reference

For completeness, the 49 development blocks with matching masks, evaluated with the same cross. These blocks informed development and are excluded from the reserved analysis. [Aggregate data](reports/development-main.json)

There were 2,288,212 input marks, 195,304,162 eligible voxels, 603 nonempty ID–block combinations and 2,235,641 contact faces. Of those eligible voxels, 188,078,199 received the right ID, 6,866,366 the wrong one and 359,597 no ID. 698,184 belonged to an ID with no mark in its block. 0 blocks had an empty evaluation set.

| Method | Mean by block | Pooled | Mean by ID | Contact pairs correct | Same ID across contact | Median sec |
|---|---:|---:|---:|---:|---:|---:|
| Six-neighbor BFS | 85.94% | 85.38% | 74.70% | 3.44% | 95.83% | 0.26 |
| 26-neighbor distance | 85.11% | 84.48% | 74.03% | 3.46% | 95.82% | 1.29 |
| Anchors, no orientation | 83.33% | 82.66% | 72.58% | 3.17% | 96.06% | 5.80 |
| Orientation from mask | 96.21% | 96.10% | 85.55% | 10.79% | 87.93% | 15.21 |
| **Orientation from CT** | 96.43% | 96.30% | 86.02% | 10.95% | 87.85% | 15.84 |

| Compared with | Mean gain, pp | Blocks better / tied / worse | Drop one block, pp | Resampled range, pp |
|---|---:|---:|---:|---:|
| face | +10.49 | 49 / 0 / 0 | +10.25 to +10.63 | +9.25 to +11.80 |
| chamfer | +11.32 | 49 / 0 / 0 | +11.05 to +11.48 | +10.07 to +12.67 |
| flat | +13.10 | 49 / 0 / 0 | +12.83 to +13.29 | +11.79 to +14.47 |
| mask | +0.22 | 36 / 0 / 13 | +0.19 to +0.23 | +0.11 to +0.33 |

## Inspection study

We added `--guard` **after seeing the primary aggregate results**. This exploratory extension changes what is withheld from a second copy. It never edits the base predictions. We tried contact bands of zero to three voxels, alone and with path scores, on the first eight available development blocks in the sorted release listing. We chose radius two plus the original review flag and applied that rule to the other 41 development blocks. These are all development results. The reserved blocks were not rescored for this extension.

| Development subset | Held back | Fraction of assigned voxels | Wrong IDs flagged | Contact endpoints flagged | Eligible voxels kept | Accuracy on kept subset |
|---|---|---:|---:|---:|---:|---:|
| First 8 | Score only | 8.92% | 67.20% | 50.03% | 90.75% | 99.01% |
| First 8 | Score + band | 12.32% | 81.81% | 89.23% | 87.37% | 99.43% |
| Other 41 | Score only | 12.92% | 71.91% | 52.37% | 86.95% | 98.82% |
| Other 41 | Score + band | 16.67% | 85.70% | 86.21% | 83.20% | 99.37% |

On the other 41 blocks, the denominators are 166,423,039 assigned of 166,680,648 eligible voxels, 6,083,415 wrong assignments and 2,402,092 distinct assigned voxels incident to reference contact faces. We count each such endpoint once, even when it touches several faces. We pool counts within each subset. The last column excludes every withheld and unresolved voxel. Higher accuracy there comes at a cost in coverage. This is a measure of error concentration. It cannot show that a proofreader works faster or that a kept surface is continuous. [Inspection results](reports/development-guard.json)

## Reproduction

Use a fresh checkout and an isolated CPython 3.11.15 environment. Read and accept the [Vesuvius data license](https://dl.ash2txt.org/LICENSE.txt) before working with the real data. Download `instance-labels-harmonized.zip` from the [original source](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumetric-instance-labels/) into a new private directory `../private` outside the repository. Keep the ZIP intact. The harness checks the archive digest before evaluation. The preparation commands request only the matched semantic masks. Keep all input material and intermediate outputs local.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m benchmark.prepare ../private reserved
python -m benchmark.prepare ../private development
python -m benchmark.evaluate ../private reserved main reproduced/reserved-main.json
python -m benchmark.evaluate ../private reserved parallel reproduced/reserved-parallel.json
python -m benchmark.evaluate ../private reserved oracle reproduced/reserved-oracle.json
python -m benchmark.evaluate ../private development main reproduced/development-main.json
python -m benchmark.guard ../private reproduced/development-guard.json
python -m benchmark.roundtrip ../private
python -m benchmark.checkreports reproduced
```

Run `python -m benchmark.checkreports reports` to check the published aggregates without the data. The evaluator caches per-block statistics in the private directory, scoped to the method and input. Use a fresh directory for a cold run. Compare the hashes of the input archive and masks before comparing scores. Different processor or numerical library builds can change near-ties. Only aggregate statistics are distributed here. `python -m benchmark.demo` rebuilds the offline web example using analytic volumes only.

**Scope.** This is seeded local instance separation. The evaluation does not establish fibre visibility, mesh continuity, recovered text, downstream reading quality or performance on another scroll. It includes no attempt to interpret the contents of any sheet.

Data used in the preparation of this evaluation were obtained from the **EduceLab-Scrolls** dataset. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. ArXiv [Cs.CV]. https://doi.org/10.48550/arXiv.2304.02084.
