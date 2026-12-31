# Evaluation Plan v4: Real Biscuits, Phone Photos

Written and committed before any photo was given to the app.

## Question

Does "Add a product" work on a real object photographed with a phone at home?

## Object and Photos

- 50 Parle-G biscuits from packs of the same size.
- Learning: 30 good biscuits, one photo each.
- Test: 20 other biscuits. Each is photographed while good, then damaged, then photographed again. This gives 20 good and 20 damaged photos.
- No learning biscuit appears in the test.
- Biscuits that are already damaged in the pack are not used.
- Shallow surface cracks from baking are normal and count as good.
- Damage, 10 biscuits each:
  - `big`: a clear piece is missing, about a quarter of the biscuit or more
  - `small`: a break all the way across with the pieces kept together (5 biscuits), or an edge chip of about 5 mm (5 biscuits)

## Photo Setup

- Same phone, position, distance, light and plain white background for all photos.
- Square (1:1) JPG photos, no flash, no zoom, no filters.
- Biscuit in the centre, front side up, same direction, with clear space on all sides.
- All photos are taken in one session. Crumbs are wiped away before each photo.
- Each test biscuit is photographed good, damaged and photographed again before moving to the next one, so a change in light affects both groups equally.
- A photo may be retaken only if it is blurred or the setup moved, and only before any photo is given to the app.

## Method

- Use `learn_product` exactly as committed, with no setting changed.
- Learn once from all 30 learning photos. Check each of the 40 test photos once.
- `score > threshold` means DEFECT, using the learned threshold.

## Reported Numbers

- Image AUROC
- Detections out of 20 and false alarms out of 20, with 95% Wilson intervals
- Detections for `big` and `small` damage separately
- Every miss and false alarm, with its heatmap

## Success Rule

All three must hold:

1. Image AUROC is at least 0.85.
2. At least 16 of 20 damaged biscuits are detected.
3. At most 4 of 20 good biscuits are false alarms.

## Honesty Rules

- No setting, threshold or photo is changed or removed after seeing results.
- The result is reported in the README even if the rule fails.
- With only 20 photos per group, one session and one phone, this is a small check, not proof that the app works on every product.
- The good and damaged test photos show the same 20 biscuits, so they are not 40 independent objects.
