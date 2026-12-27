# Evaluation Report

Generated from `results/ae/*.json`, `results/ae/*_history.csv`, `results/patchcore/*.json`, and `results/HEATMAP_NOTES.md`.

## Per-Category Results

| Category | Model | Image AUROC | Pixel AUROC | Pixel AP | FAR @ 95% Recall | Detections (95% Wilson CI) | False Alarms (95% Wilson CI) | Median Inference (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | Autoencoder | 0.6921 | 0.6522 | 0.1717 | 95.0% (rec 95.2%) | 30/63 (47.6%, [35.8%, 59.7%]) | 0/20 (0.0%, [0.0%, 16.1%]) | 9.63 |
| bottle | PatchCore | 1.0000 | 0.9777 | 0.7412 | 0.0% (rec 95.2%) | 63/63 (100.0%, [94.3%, 100.0%]) | 0/20 (0.0%, [0.0%, 16.1%]) | 89.38 |
| carpet | Autoencoder | 0.5654 | 0.7437 | 0.1935 | 92.9% (rec 95.5%) | 32/89 (36.0%, [26.8%, 46.3%]) | 9/28 (32.1%, [17.9%, 50.7%]) | 10.01 |
| carpet | PatchCore | 0.9815 | 0.9879 | 0.5897 | 7.1% (rec 95.5%) | 88/89 (98.9%, [93.9%, 99.8%]) | 8/28 (28.6%, [15.3%, 47.1%]) | 111.06 |
| transistor | Autoencoder | 0.5121 | 0.6194 | 0.1126 | 95.0% (rec 95.0%) | 4/40 (10.0%, [4.0%, 23.1%]) | 1/60 (1.7%, [0.3%, 8.9%]) | 9.41 |
| transistor | PatchCore | 0.9950 | 0.9654 | 0.6648 | 1.7% (rec 95.0%) | 40/40 (100.0%, [91.2%, 100.0%]) | 4/60 (6.7%, [2.6%, 15.9%]) | 87.61 |

FAR @ 95% Recall is descriptive only: its threshold is chosen using test labels. The deployable threshold uses validation images only.

## Model Averages Across Categories

| Model | Mean Image AUROC | Mean Pixel AUROC | Mean Pixel AP | Max Median Inference (s) |
|---|---:|---:|---:|---:|
| Autoencoder | 0.5899 | 0.6718 | 0.1593 | 0.0100 |
| PatchCore | 0.9922 | 0.9770 | 0.6652 | 0.1111 |

## Success Rule Verdict (`EVALUATION_PLAN.md`)

1. **Mean image AUROC >= +0.03 above Autoencoder**: PASS (PatchCore 0.9922 vs Autoencoder 0.5899, diff = +0.4023)
2. **No category > 0.02 below Autoencoder**: PASS (bottle: +0.3079, carpet: +0.4161, transistor: +0.4829)
3. **Median CPU inference time < 1.0s in every category**: PASS (bottle: 0.0894s, carpet: 0.1111s, transistor: 0.0876s)

**Verdict**: **PatchCore WINS** (all 3 criteria satisfied).

## Heatmap review

PatchCore carpet: 8 of 28 good test images were flagged. In the 5
highest-scoring ones, no damage was visible to the eye and the
response was weak and diffuse, often near the edges. The one missed
defect was a thin, faint metal sliver with no noticeable heatmap
response. Input resolution is a possible cause (not tested).
The threshold was not changed.

## Limitations

- **Autoencoder 50-epoch cap**: Training reached the 50-epoch limit without triggering early stopping (bottle (epochs=50, best_epoch=49, best_val_loss=0.002159); carpet (epochs=50, best_epoch=50, best_val_loss=0.003930); transistor (epochs=50, best_epoch=50, best_val_loss=0.001006)), so those models may still be under-trained.
- **Simplified PatchCore**: Uses frozen ImageNet ResNet-18 (`layer2` + `layer3`) with a 10% greedy coreset and no neighborhood score reweighting, differing from the full PatchCore paper.
- **Small test-set sample counts**: (bottle: 20 good / 63 defect, carpet: 28 good / 89 defect, transistor: 60 good / 40 defect); each individual image shifts rates noticeably.
- **Validation-only deployable threshold vs. observed false-alarm rates**: Set at the 95th percentile of `val_scores` (expected ~5% false-alarm rate on in-distribution good samples, without test-set tuning). Observed test false-alarm rates (95% Wilson CI): Autoencoder/bottle: 0.0% [0.0%, 16.1%]; PatchCore/bottle: 0.0% [0.0%, 16.1%]; Autoencoder/carpet: 32.1% [17.9%, 50.7%]; PatchCore/carpet: 28.6% [15.3%, 47.1%]; Autoencoder/transistor: 1.7% [0.3%, 8.9%]; PatchCore/transistor: 6.7% [2.6%, 15.9%]. Models/categories whose 95% Wilson interval lies fully above 5%: Autoencoder/carpet (32.1%, 95% CI [17.9%, 50.7%]); PatchCore/carpet (28.6%, 95% CI [15.3%, 47.1%]).
