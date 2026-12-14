# Evaluation plan locked before the reserved run

14 December 2026. EduceLab-Scrolls, PHercParis4 (Scroll 1). The archive and the directory listing were checked before developing the method. No reserved cube was used to choose parameters. This is a dated analysis plan in the project, without an external preregistration.

## Test material

Use the harmonized release of 80 labeled 256³ blocks. Hold all 25 whose z origins fall within the inclusive interval [1744, 2256] together. This keeps neighboring tiles of the same slab together. The other 55 constitute development material. Six development cubes have no matching upstream mask in the official directory. All 25 reserved cubes have one. Fail on missing reserved inputs or unexpected geometry.

The practical input is the Vesuvius Challenge binary 3D U-Net semantic mask, registered scan and sparse proofread instance traces. A trace is simulated by revealing every annotated positive ID on the semantic foreground in three planes, one at index 128 on each axis. Blank labels on those planes remain unknown. This is an idealized editing task with exactly aligned, consistently identified marks. It does not measure human annotation time. No instance IDs outside these planes reach the splitter. No model is fitted.

## Primary comparison

Compare the proposed CT-guided method to full-resolution 26-neighbor geometric propagation, using the same marks and binary foreground. The primary endpoint is the unweighted mean over all 25 cubes of the fraction of eligible voxels assigned the exact reference ID. Eligible means off all seed planes, in both the semantic mask and the annotated foreground. Abstentions and sheets without a corresponding marker stay in the denominator as failures. Give zero to an empty cube and report the count. Neither label permutation nor alignment after inference is allowed. Report all cubes, including losses.

Two more geometric controls use face-neighbor BFS and the same compact anchor graph with no directional terms in either propagation or lifting. Also run the proposed method using only the binary indicator for normals. This last comparison isolates the value of the CT image. The reference solver and both controls are defined in this repository. This is not a comparison to VC3D or an automatic meshing system.

## Frozen choices

- Gaussian gradient prefilter σ = 1.5 voxels, tensor integration σ = 3 cells, cell width 2 voxels. Six power iterations.
- Link offsets with integer squared norm 1 through 6 and centroid distance at most √43. Multiply bend by 125. Penalize squared through-plane displacement beyond 0.1 voxel by 350. Add six times squared normal displacement when lifting.
- Preserve every individual marker. A mixed anchor uses the last encountered ID in ZYX scan order and flags its unmarked voxels for review. Reject an assignment unless its ID appears on the same six-connected input component. This final check applies to the compact methods. Each full-resolution baseline uses its own connectivity directly.
- Score the review queue at an integer threshold of 175 on assigned voxels only. Unassigned foreground gets a separate code of 255. The queue is a ranking aid, not a calibrated probability.

## Secondary evidence

Report pooled correct, wrong and unknown counts, input coverage, share of the full off-plane reference recovered, macro recall over nonempty instance-cube pairs and exact contact-edge handling. A contact is a face-adjacent pair of eligible voxels with different reference IDs. Count how often both IDs are correct and how often one nonzero output ID spans both endpoints. This is stricter than a boundary within a tolerance.

Report time inside prediction, paired cube signs, leave-one-out mean difference range and the 2.5% and 97.5% quantiles of 10,000 paired cube resamples (seed 7322). Resampling describes sensitivity to cube mix only. The cubes are adjacent, from one scroll, and not independent observations of different scrolls.

Run two robustness conditions for the face, chamfer and CT-guided solvers. First replace the cross with two parallel z planes at 64 and 192 on the same semantic input. Then use the original cross but collapse all positive reference IDs to binary foreground instead of using the upstream mask. This last condition provides an idealized foreground and is always reported separately. Do not retune on results, change traces between methods, or claim recovery of missing foreground, readable text, proven user time savings or transfer to other scans.

## Attribution

Data used in the preparation of this analysis were obtained from the EduceLab-Scrolls dataset. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. ArXiv [Cs.CV]. https://doi.org/10.48550/arXiv.2304.02084.

Data remain under the [Vesuvius data terms](https://dl.ash2txt.org/LICENSE.txt). Only the code, synthetic examples and aggregate geometry results may be distributed with this project. No image, annotated cube, prediction volume or text from a scroll is included.
