# Evaluation Plan v3: Learning a New Product From 40 Photos

Written and committed before the hazelnut data is used in any run.

## Question

Does "Add a product" work on a product this project has never used, when it learns from only 40 good photos?

## Data

- MVTec AD category `hazelnut`, not used before in this project.
- Learning photos come only from `train/good`.
- Test photos are the whole `test` folder (good and all defect types).

## Method

- Use `learn_product` exactly as committed, with no setting changed: 256 resize, 224 crop, ResNet-18, 10% coreset, 5-fold threshold at the 95th percentile.
- Sort the `train/good` file names. For each seed 42, 43, 44, 45 and 46, pick 40 photos at random. This gives 5 separate learned products.
- Check every test photo once with each of the 5 products, using its own learned threshold.
- `score > threshold` means DEFECT.

## Reported Numbers

For each seed, and as a mean with minimum and maximum:

- Image AUROC
- Detections: defective photos marked DEFECT
- False alarms: good photos marked DEFECT
- Detections for each defect type
- Learning time and median time per check

## Success Rule

All three must hold for the mean over the 5 seeds:

1. Image AUROC is at least 0.90.
2. At least 80% of defective photos are detected.
3. At most 20% of good photos are false alarms.

## Honesty Rules

- No setting, threshold or photo choice is changed after seeing test results.
- All 5 seeds are reported, including the worst one.
- If the rule fails, the failure is reported in the README.
- Any later change needs a new plan and a category not used before.
- The 5 seeds share the same test photos, so their spread shows the effect of photo choice only, not the full uncertainty.
