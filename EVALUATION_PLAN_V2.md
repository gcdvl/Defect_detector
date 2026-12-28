# Evaluation Plan v2 (written before any v2 code or runs)

## Question
Does a larger input size (`resize 384, crop 336`) improve simplified PatchCore over v1 (`resize 256, crop 224`)?

## Fixed Settings
- **v1**: resize `256x256`, center crop `224x224`.
- **v2**: resize `384x384`, center crop `336x336`.
- **Unchanged**: frozen ImageNet ResNet-18 (`IMAGENET1K_V1`), `layer2` + upsampled `layer3`, `3x3` average pooling, `10%` greedy k-center coreset from `train` split only, `seed 42`, `80/20` train/validation split, `95th` percentile of validation scores as the deployable threshold (`score > threshold`), Gaussian smoothing `sigma 4`, `image_score = max(heatmap)`.
- **Comparable pixel grid**: Both v1 and v2 upsample patch distances to a `224x224` heatmap (with `sigma 4`) and evaluate against the same `224x224` ground-truth masks (`resize 256, crop 224`, nearest-neighbor).
- **No other input sizes will be tried.** Results will be reported in full even if v2 loses.

## Categories
- **Confirmatory (not used in v1)**: `screw` and `grid`. Run both v1 and v2 on them.
- **Exploratory only**: `bottle`, `carpet`, `transistor`. Also report whether `carpet` `metal_contamination/000.png` is detected under v2.

## Metrics (per category, for both v1 and v2)
- Image AUROC, plus a **95% paired bootstrap confidence interval** for each `v2 - v1` image AUROC difference:
  - Paired (same resampled images for v1 and v2), resampling `good` and `defect` images separately (stratified).
  - `10,000` resamples, `seed 42`, `2.5` and `97.5` percentiles.
  - Not part of the win rule; however, if the interval includes `0`, the report must state that the difference is uncertain even if v2 wins.
- Pixel AUROC and pixel average precision (pooled over all `224x224` test pixels).
- Deployable-threshold recall (`detections / n_defect`) and false-alarm rate (`false_alarms / n_good`), plus descriptive `FAR @ 95% recall`.
- Median CPU inference time (batch size 1, tensor to `224x224` heatmap, excluding disk loading, after 5 warm-up images).
  - For `screw` and `grid`, timings for both `input224` and `input336` are measured on the same laptop, plugged in, with other apps closed.

## Success Rule (v2 vs v1 on confirmatory categories `screw` and `grid`)
v2 wins only if **ALL** are true:
1. Mean image AUROC over `screw` and `grid` is at least `0.01` above v1.
2. Neither `screw` nor `grid` is more than `0.01` below v1 in image AUROC.
3. Median CPU inference time is under `1.0` second in both `screw` and `grid`.

## Outputs & Isolation
- All runs for this experiment go in `outputs/patchcore_v2/input224/` and `outputs/patchcore_v2/input336/`, and `results/patchcore_v2/input224/` and `results/patchcore_v2/input336/`.
- Existing v1 folders (`outputs/patchcore/` and `results/patchcore/`) receive no new files.
- For `bottle`, `carpet`, and `transistor`, use the existing v1 results (`outputs/patchcore/` and `results/patchcore/`) as the `224` side.
