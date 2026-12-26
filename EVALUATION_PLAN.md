# Evaluation plan (written before any model exists)

## Data
- MVTec AD: bottle, carpet, transistor. One model per category.
- train/good split 80/20 into train and validation, seed 42.
- Test images are used only for final scoring. No tuning on them.
- Input: resize 256, center crop 224.

## Methods (settings fixed)
- Autoencoder: 4 downsampling conv layers, MSE loss, Adam lr 0.001, batch 16,
  max 50 epochs, stop after 5 epochs without lower validation loss, keep best.
  Heatmap: squared error per pixel, averaged over colours.
- PatchCore (simplified): ImageNet ResNet-18, layer2 + layer3 features,
  3x3 average pooling, memory bank from train only, greedy coreset 10%.
  Heatmap: distance to nearest stored patch, upsampled to 224.
  No score reweighting (differs from the paper).
- Both: Gaussian smoothing sigma 4. Image score = heatmap maximum. Seed 42.

## Metrics, per category
- Image AUROC.
- Pixel AUROC and pixel average precision, over all test pixels.
- False-alarm rate at 95% recall (descriptive: uses test labels). Report actual recall.
- Deployable threshold: 95th percentile of validation image scores.
  Score above it = defect. Report test recall and false-alarm rate.
- Inference time: CPU, batch size 1, image tensor to heatmap, excluding
  disk loading. Median after 5 warm-up images.
- Report image counts next to rates.

## Success rule
PatchCore wins only if ALL are true:
1. Mean image AUROC over 3 categories is at least 0.03 above the autoencoder.
2. No category is more than 0.02 below the autoencoder.
3. Median inference time is under 1 second in every category.

## Changes
Any change after test results are seen is logged here with date and reason,
and both old and new results are reported.
Added before any result: autoencoder encoder channels 32, 64, 128, 128; decoder mirrors it; sigmoid output.
