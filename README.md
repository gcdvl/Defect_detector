# Defect-Detector

[![Tests](https://github.com/gcdvl/Defect_detector/actions/workflows/tests.yml/badge.svg)](https://github.com/gcdvl/Defect_detector/actions/workflows/tests.yml)

Upload about 40 good photos of a product, and the app learns what "good" looks like. It then checks new photos: **OK** or **DEFECT**, with a heatmap showing where. It never needs photos of defects to learn, and it runs on a laptop CPU.

![Demo: the app learns a metal nut from 40 photos, then finds a damaged one](docs/demo.gif)

*Learning a new product from 40 good photos, then checking a damaged one. The waiting time is cut. This is one clear example: in the [v5](#v5-does-it-cope-with-changed-conditions-and-fewer-photos) tests with 40 photos, the app found 96.8% of metal nut defects, with 6.1% false alarms.*

| Test | Question | Outcome |
|---|---|---|
| [v1](#results) | Does PatchCore beat an autoencoder on 3 MVTec AD categories? | Yes: 0.992 vs 0.590 mean image AUROC |
| [v2](#v2-does-a-larger-input-help) | Does a larger input help? | Rule met, but the gain is uncertain |
| [v3](#v3-can-it-learn-a-new-product-from-40-photos) | Can it learn a new product from 40 photos? | Yes: 95.4% of defects found, 1.0% false alarms |
| [v4](#v4-does-it-work-on-my-own-phone-photos) | Does it work on my own phone photos? | Failed by one: 20/20 defects found, but 5/20 false alarms (limit 4) |
| [v5](#v5-does-it-cope-with-changed-conditions-and-fewer-photos) | Can it cope with small light, focus and angle changes? | Yes: false alarms fell from 27.6% to 15.3% on capsule. Learning from fewer photos did not work |

The rules for each test were committed before it was run, and nothing was tuned on that test's photos. v5 was designed on products from earlier tests, then tested on two new ones.

## Who Is This For?

Someone who checks the same item again and again, such as a small factory or packing unit. Photographing about 40 good items takes a few minutes, and no defective ones are needed.

- **Good fit:** rigid items that look nearly the same each time, photographed with a fixed camera.
- **Poor fit:** one-off items, soft items that change shape (such as bags), or random customer photos.
- **One side at a time:** the app sees only what is in the photo. To check every side, add each side as its own product.

## Results

Trained on good images only, on `bottle`, `carpet` and `transistor`. PatchCore meets all three criteria in [EVALUATION_PLAN.md](EVALUATION_PLAN.md), with at most 0.1111 s median CPU inference time.

| Category | Model | Image AUROC | Pixel AUROC | Detections | False Alarms | Median Inference (ms) |
|---|---|---:|---:|---:|---:|---:|
| bottle | Autoencoder | 0.6921 | 0.6522 | 30/63 (47.6%, [35.8%, 59.7%]) | 0/20 (0.0%, [0.0%, 16.1%]) | 9.63 |
| bottle | PatchCore | 1.0000 | 0.9777 | 63/63 (100.0%, [94.3%, 100.0%]) | 0/20 (0.0%, [0.0%, 16.1%]) | 89.38 |
| carpet | Autoencoder | 0.5654 | 0.7437 | 32/89 (36.0%, [26.8%, 46.3%]) | 9/28 (32.1%, [17.9%, 50.7%]) | 10.01 |
| carpet | PatchCore | 0.9815 | 0.9879 | 88/89 (98.9%, [93.9%, 99.8%]) | 8/28 (28.6%, [15.3%, 47.1%]) | 111.06 |
| transistor | Autoencoder | 0.5121 | 0.6194 | 4/40 (10.0%, [4.0%, 23.1%]) | 1/60 (1.7%, [0.3%, 8.9%]) | 9.41 |
| transistor | PatchCore | 0.9950 | 0.9654 | 40/40 (100.0%, [91.2%, 100.0%]) | 4/60 (6.7%, [2.6%, 15.9%]) | 87.61 |

Full metrics, 95% Wilson confidence intervals, and the success rule verdict are in [results/REPORT.md](results/REPORT.md).

## v2: Does a Larger Input Help?

The rules were committed in [EVALUATION_PLAN_V2.md](EVALUATION_PLAN_V2.md) before any v2 code. Only the PatchCore input size changed (224 to 336 px). It was tested on two new categories.

| Category | AUROC at 224 | AUROC at 336 | Difference (95% bootstrap interval) | Detections | False alarms |
|---|---:|---:|---:|---:|---:|
| screw | 0.9637 | 0.9816 | +0.0178 [-0.0031, +0.0426] | 100 to 111 of 119 | 2 to 1 of 41 |
| grid | 0.9173 | 0.9574 | +0.0401 [-0.0058, +0.0936] | 47 to 42 of 57 | 0 to 0 of 21 |

- **Verdict:** 336 px meets the pre-set win rule, but both intervals include 0, so the gain is uncertain.
- **Not better everywhere:** grid detections fell at the saved threshold. In exploratory runs, AUROC fell on carpet (0.9815 to 0.9763) and transistor (0.9950 to 0.9779).
- **Carpet miss:** the defect missed at 224 px is detected at 336 px, but total carpet misses rose from 1 to 6.
- **Cost:** inference is about 4 times slower (0.40 to 0.51 s per image on screw and grid).

Full report: [results/patchcore_v2/REPORT_V2.md](results/patchcore_v2/REPORT_V2.md).

## v3: Can It Learn a New Product From 40 Photos?

The rules were committed in [EVALUATION_PLAN_V3.md](EVALUATION_PLAN_V3.md) before the test. The app's "Add a product" feature learned `hazelnut`, a category not used before, from 40 random good photos. This was repeated with 5 different random picks.

| Metric | Mean | Min | Max | Rule |
|---|---:|---:|---:|---:|
| Image AUROC | 0.9978 | 0.9950 | 1.0000 | at least 0.90 |
| Defects found | 95.4% | 94.3% | 97.1% | at least 80% |
| False alarms | 1.0% | 0.0% | 2.5% | at most 20% |

- **Verdict:** all three rules passed.
- **Weak spot:** `cut` defects, with 73 of 85 found across the 5 runs.
- **Speed:** about 1 minute to learn and 0.04 s per check on a laptop CPU.
- **Limit:** this is one category of clean lab photos, and all 5 runs share the same test photos.

Full report: [results/learn40/REPORT_V3.md](results/learn40/REPORT_V3.md).

## v4: Does It Work on My Own Phone Photos?

The rules were committed in [EVALUATION_PLAN_V4.md](EVALUATION_PLAN_V4.md) before any photo was given to the app. It learned Parle-G biscuits from 30 phone photos taken at home, then checked 20 other biscuits, each photographed good and then damaged.

| Metric | Result (95% Wilson interval) | Rule | |
|---|---:|---:|---|
| Image AUROC | 0.9950 | at least 0.85 | Pass |
| Damaged biscuits found | 20/20 [83.9%, 100.0%] | at least 16 | Pass |
| False alarms | 5/20 [11.2%, 46.9%] | at most 4 | **Fail** |

- **Verdict: FAIL**, by one false alarm. All 10 small defects (thin breaks and 5 mm chips) and all 10 big ones were found.
- **Why:** in 2 of the 5 false alarms, the heatmap points to crumbs or specks on the paper. In the other 3 it covers the biscuit itself, and changes in distance and angle are a likely cause.
- **Drift:** 4 of the 5 false alarms were in the second half of the test photos, which suggests the setup slowly moved away from the learning photos.
- **Not tuned afterwards:** the threshold was left as learned, because changing it now would be tuning on the test photos.
- **Limit:** this is a small test with one object, one phone and one session.

| Small chip, found | Good biscuit, false alarm caused by a crumb |
|---|---|
| ![Chip found](docs/biscuit-detected.png) | ![False alarm from a crumb](docs/biscuit-false-alarm.png) |

Full report: [results/phone/REPORT_V4.md](results/phone/REPORT_V4.md).

## v5: Does It Cope With Changed Conditions and Fewer Photos?

The fix tested here: also learn from slightly changed copies of each good photo (rotated 3 degrees each way, darker, brighter). The memory bank keeps the same size, and a photo and its copies always stay in the same cross-validation fold.

Seven versions were compared on products from earlier tests, and one was chosen by a rule fixed beforehand. [EVALUATION_PLAN_V5.md](EVALUATION_PLAN_V5.md) was then committed before the final test on two new products, `capsule` and `metal_nut`. Each test photo was checked as it is, and also darker, brighter, slightly blurred and rotated by 5 degrees. Learning used 20 photos, repeated with 5 random picks.

| Metric (mean of 5 picks) | Product | Without copies | With copies |
|---|---|---:|---:|
| False alarms, changed photos | capsule | 27.6% | **15.3%** |
| False alarms, changed photos | metal_nut | 5.6% | 4.5% |
| Defects found, unchanged photos | capsule | 60.9% | 65.1% |
| Defects found, unchanged photos | metal_nut | 94.4% | 95.1% |
| Image AUROC, unchanged photos | capsule | 0.8831 | 0.8904 |
| Image AUROC, unchanged photos | metal_nut | 0.9854 | 0.9876 |

- **Verdict: PASS.** All four parts of the rule were met.
- **Where it helps:** mostly brighter capsule photos, where false alarms fell from 61.2% to 25.3%. Metal nuts already lie at random angles, so there was little to gain.
- **It depends on the photos:** 3 of the 5 capsule picks improved by 18 to 24 points. The other 2 started below 5% and barely changed.
- **Fewer photos: no.** No count (10, 20 or 40) met the limits on both products. Metal nut passed from 10 photos, but capsule found only 67.9% of defects even with 40 (limit 80%). The app minimum stays at 20.
- **Cost:** learning takes about 73 s instead of 12 s for 20 photos, and about 5 minutes instead of 1 for 40.
- **Limit:** the changes are made by software, so this does not prove that it handles real changes in light or camera position. It does not change the v4 result: in practice runs, good biscuits still caused many false alarms.

Full report: [results/v5/REPORT_V5.md](results/v5/REPORT_V5.md), with more tables in [EXTRA_TABLES.md](results/v5/EXTRA_TABLES.md). Practice runs: [results/v5_practice/REPORT_PRACTICE.md](results/v5_practice/REPORT_PRACTICE.md).

## Examples

![PatchCore bottle detection example](docs/example-detected.png)
*Success: PatchCore on `bottle` (`broken_small/003.png`) correctly flags the defect.*

![PatchCore carpet missed defect example](docs/example-missed.png)
*Miss: the one `carpet` miss (`metal_contamination/000.png`), a thin faint sliver with no noticeable heatmap response.*

## Demo

![Local Gradio demo screenshot](docs/demo.png)

A local Gradio page with two tabs. **Check a photo:** pick a product, upload a photo, and see the verdict, the score and a red spot where the photo looks different (the full heatmap is one tick away). **Add a product:** upload at least 20 good photos (about 40 is better) and the app learns a new product. Tick "Handle small light and angle changes" to use the v5 method, which is slower and off by default. The slider changes only the live verdict, not the reported results. New photos must look like the learning photos: same angle, distance, light and background.

To run the demo, use PowerShell (it opens at `http://127.0.0.1:7860`). "Add a product" works straight away. The built-in products appear only after you run their PatchCore train and evaluate steps, because the memory banks are not in the repo.

```powershell
git clone https://github.com/gcdvl/Defect_detector.git
cd Defect_detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-demo.txt
python app.py
```

## How It Works

- **Autoencoder** (`defect/autoencoder.py`): 4 downsampling/upsampling conv layers (channels 32, 64, 128, 128, sigmoid output) trained with MSE loss, Adam (lr 0.001), batch size 16, max 50 epochs, and early stopping after 5 epochs without lower validation loss. The heatmap is per-pixel squared error averaged over RGB and smoothed with Gaussian sigma 4; the image score is the heatmap maximum.
- **Simplified PatchCore** (`defect/patchcore.py`): frozen ImageNet ResNet-18 (`layer2` + bilinearly upsampled `layer3`), 3x3 average pooling, and a 10% greedy k-center coreset built from training patches only (no score reweighting). The heatmap is the nearest-patch Euclidean distance upsampled to 224x224 and smoothed with Gaussian sigma 4; the image score is the heatmap maximum.

## Evaluation Rules

- [EVALUATION_PLAN.md](EVALUATION_PLAN.md) was written before any model existed.
- Models are trained and validated on `train/good` images only (80/20 split, seed 42).
- Test images are used only for final scoring; the deployable threshold is fixed at the 95th percentile of validation image scores with no tuning on test data.

## Setup and Reproduce

Tested on Windows 11, Python 3.14, CPU only.

PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**v1.** Place MVTec AD under `data/mvtec/{bottle,carpet,transistor}/`, then run in PowerShell:

```powershell
python -m pytest -q
python scripts/check_data.py

foreach ($cat in @("bottle", "carpet", "transistor")) {
  python scripts/train_ae.py --category $cat
  python scripts/evaluate_ae.py --category $cat
  Copy-Item "outputs/ae/$cat/metrics.json" "results/ae/$cat.json"
  python scripts/train_patchcore.py --category $cat
  python scripts/evaluate_patchcore.py --category $cat
  Copy-Item "outputs/patchcore/$cat/metrics.json" "results/patchcore/$cat.json"
}

python scripts/make_heatmaps.py
python scripts/make_report.py
```

**v2.** Run v1 first. Add `screw` and `grid` to `data/mvtec/`, then:

```powershell
foreach ($cat in @("screw", "grid")) {
  python scripts/train_patchcore.py --category $cat --out outputs/patchcore_v2/input224
  python scripts/evaluate_patchcore.py --category $cat --out outputs/patchcore_v2/input224
  Copy-Item "outputs/patchcore_v2/input224/$cat/metrics.json" "results/patchcore_v2/input224/$cat.json"
}
foreach ($cat in @("screw", "grid", "bottle", "carpet", "transistor")) {
  python scripts/train_patchcore.py --category $cat --out outputs/patchcore_v2/input336 --resize 384 --crop 336
  python scripts/evaluate_patchcore.py --category $cat --out outputs/patchcore_v2/input336 --resize 384 --crop 336
  Copy-Item "outputs/patchcore_v2/input336/$cat/metrics.json" "results/patchcore_v2/input336/$cat.json"
}
python scripts/compare_v2.py
```

**v3.** Add `hazelnut` to `data/mvtec/`. The script refuses to overwrite results, so move `results/learn40` away first:

```powershell
python scripts/evaluate_new_product.py
```

**v4.** Run with `python scripts/evaluate_phone_photos.py`. The biscuit photos are not in the repo, so this needs your own photos in the folders described in the script.

**v5.** Add `capsule` and `metal_nut` to `data/mvtec/`. The script refuses to overwrite results, so move `results/v5` and `outputs/v5` away first. It takes about 1.5 hours on a laptop CPU:

```powershell
python scripts/evaluate_v5.py
```

## Project Layout

- `app.py`: Gradio demo with "Check a photo" and "Add a product"
- `defect/`: data loading, metrics, autoencoder, PatchCore, `products.py` (learning a new product) and `robust.py` (learning from changed copies)
- `scripts/`: training, evaluation, heatmaps and reports
- `tests/`: unit tests, run on every push with GitHub Actions
- `EVALUATION_PLAN*.md`: the rules for each test, committed before it was run
- `results/`: reports and scores for each test
- `docs/`: images used in this README

## Limitations

- **Carpet false alarms**: PatchCore had 28.6% (8/28) false alarms on `carpet` at the validation-only deployable threshold, versus 7.1% at 95% recall (descriptive, using test labels).
- **Autoencoder 50-epoch cap**: All three categories hit the 50-epoch limit without early stopping, so the autoencoder may be under-trained.
- **Simplified PatchCore**: Uses frozen ResNet-18 features and a 10% coreset without neighborhood score reweighting.
- **Small test counts and resolution**: Test sets have 20–60 good and 40–89 defect images per category, and inputs are resized to 256x256 and center-cropped to 224x224.
- **Learning photos must all be good**: Even one defective photo in "Add a product" can teach the app that the defect is normal, so it may miss similar defects.
- **40 photos may not be enough**: On `capsule`, only about two thirds of defects were found even after learning from 40 photos.
- **Sensitive to the photo setup**: Crumbs, specks, or a change in distance, angle or light can cause false alarms. Use a fixed phone and a clean background.

## Dataset Credit

Uses the MVTec AD dataset (Bergmann et al., "MVTec AD", CVPR 2019), licensed under CC BY-NC-SA 4.0. The full dataset is not included in this repository; the images in `docs/` are adapted from it (resized, cropped, heatmap added), and the demo screenshot also shows MVTec AD images, under CC BY-NC-SA 4.0.

The biscuit photos were taken by me.

## License

The code is under the [MIT License](LICENSE). MVTec AD images keep their own CC BY-NC-SA 4.0 license.
