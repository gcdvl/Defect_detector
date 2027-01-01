# Evaluation Plan v5: Changed Conditions and Fewer Photos

Written and committed before `capsule` or `metal_nut` is opened or used in any run.

## Questions

1. Does learning from slightly changed copies of the good photos cut false alarms when light, focus or angle changes, without missing more defects?
2. How few good photos are enough?

## Versions Compared

- **Current app**: bank from the original photos, threshold from held-out originals.
- **New version (`C_mild`)**: 4 copies of each photo are added to the bank (rotated -3 and +3 degrees, brightness x0.85 and x1.15). The threshold also uses the changed copies of held-out photos.

Everything else is the same for both: 256 resize, 224 crop, ResNet-18, 5 folds, 95th percentile threshold. The new version's bank has the same number of rows as the current app's bank. A photo and all its copies always stay in the same fold.

## How the New Version Was Chosen

Seven versions were compared on practice data (biscuit, screw, transistor, hazelnut), with results in `results/v5_practice`. The selection rule was fixed before that run: fewest false alarms on changed photos among versions that keep detection and AUROC close to the current app, taking the simplest version within 2 points of the best. It chose `C_mild`.

What practice showed at 20 photos:

- False alarms on changed photos fell from 29.9% to 19.7% on average.
- The gain was large for transistor (31.5% to 6.5%), smaller for biscuit (72.1% to 59.2%), and under 2 points for screw and hazelnut.
- Transistor detection on unchanged photos fell by 9.2 points (81.7% to 72.5%).
- Screw did not work with 20 photos in any version (AUROC 0.67 to 0.72).

The pass rule below was written after seeing these practice results.

## Data

- MVTec AD `capsule` and `metal_nut`, not used before in this project.
- Capsules are photographed in roughly one pose. Metal nuts lie at random angles, so the 5 degree rotation is a real test only for capsule.
- From the sorted `train/good` file names, 60 photos are set aside with seed 0 as extra good test photos. They are never used for learning.
- For each seed 42, 43, 44, 45 and 46, 40 learning photos are picked from the rest. The 5, 10 and 20 photo sets are the first photos of the same 40.
- Test photos are the whole `test` folder plus the 60 extras.

## Test Conditions

Each test photo, good and defective, is checked unchanged and with 4 changes, one at a time:

- darker (brightness x0.75)
- brighter (brightness x1.25)
- slight blur (radius 1 at 256 px)
- rotated by 5 degrees

Blur is never used in the copies. The rotation and brightness values differ from those in the copies. Thresholds are fixed after learning and are not changed for any condition. `score > threshold` means DEFECT.

## Reported Numbers

For each product, version and number of photos, as a mean with minimum and maximum over the 5 picks:

- Image AUROC, detections and false alarms, unchanged and for each change
- False alarms on the `test/good` photos alone, without the extras
- Detections for each defect type
- Learning time

## Success Rule

Measured at 20 learning photos, using means over the 5 picks. "Changed photos" means the average of the 4 changes. All four must hold:

1. **Capsule**: false alarms on changed photos are at most 20%, and at least 10 points lower than the current app.
2. **Metal nut**: false alarms on changed photos are at most 20%, and at most 2 points higher than the current app.
3. **Detection on unchanged photos**: at most 5 points lower than the current app on average over both products, and at most 10 points lower on either one.
4. **Image AUROC on unchanged photos**: at most 0.01 lower than the current app on average over both products.

If the current app has under 10% false alarms on changed capsule photos, part 1 cannot pass. That is reported as "no fix was needed on capsule", and the verdict is still FAIL.

## Smallest Number of Photos

This is a separate result and does not affect the verdict above.

- A count passes if both products reach AUROC 0.90, 80% detection and at most 20% false alarms on unchanged photos, using means over the 5 picks.
- The smallest passing count is the smallest of 10, 20 and 40 that passes and where every larger count also passes.
- It is worked out for both versions. The app uses the result of the version it ships with.
- If no count passes, the app minimum stays at 20 and the README says that 40 photos were not enough for both products.
- 5 photos is reported only. A threshold from 5 scores is too unstable to rely on.

## What Happens After

- If the success rule passes, the new version becomes an option in the app.
- If it fails, the app keeps its current learning method and the README reports the failure.

## Honesty Rules

- No setting, threshold, photo or rule is changed after seeing test results.
- All 5 picks are reported, including the worst one.
- The final test is run once. If it stops because of a bug, the bug is fixed, the whole test is run again and this is stated in the report.
- The changes are made by software. They are not the same as real changes in light, focus or camera position.
- The 5 picks share the same test photos, so their spread shows the effect of photo choice only, not the full uncertainty.
- The biscuit photos were used for practice here, so they do not change the v4 FAIL.
