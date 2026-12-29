# PatchCore v2 Evaluation Report (`input224` vs `input336`)

## Results by Category

| Split | Category | Input | Image AUROC | AUROC Diff (336-224, 95% Boot CI) | Pixel AUROC | Pixel AP | Recall | False Alarms | FAR @ 95% Recall | Median Inference (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Confirmatory | screw | 224 | 0.9637 | - | 0.9901 | 0.3267 | 100/119 (84.0%) | 2/41 (4.9%) | 24.4% | 126.95 |
| Confirmatory | screw | 336 | 0.9816 | +0.0178 [-0.0031, +0.0426] | 0.9936 | 0.4752 | 111/119 (93.3%) | 1/41 (2.4%) | 12.2% | 514.48 |
| Confirmatory | grid | 224 | 0.9173 | - | 0.9699 | 0.2910 | 47/57 (82.5%) | 0/21 (0.0%) | 81.0% | 111.80 |
| Confirmatory | grid | 336 | 0.9574 | +0.0401 [-0.0058, +0.0936] | 0.9887 | 0.4347 | 42/57 (73.7%) | 0/21 (0.0%) | 28.6% | 401.84 |
| Exploratory | bottle | 224 | 1.0000 | - | 0.9777 | 0.7412 | 63/63 (100.0%) | 0/20 (0.0%) | 0.0% | 89.38 |
| Exploratory | bottle | 336 | 1.0000 | +0.0000 [+0.0000, +0.0000] | 0.9808 | 0.7809 | 62/63 (98.4%) | 0/20 (0.0%) | 0.0% | 346.30 |
| Exploratory | carpet | 224 | 0.9815 | - | 0.9879 | 0.5897 | 88/89 (98.9%) | 8/28 (28.6%) | 7.1% | 111.06 |
| Exploratory | carpet | 336 | 0.9763 | -0.0052 [-0.0321, +0.0249] | 0.9841 | 0.5700 | 83/89 (93.3%) | 5/28 (17.9%) | 17.9% | 424.97 |
| Exploratory | transistor | 224 | 0.9950 | - | 0.9654 | 0.6648 | 40/40 (100.0%) | 4/60 (6.7%) | 1.7% | 87.61 |
| Exploratory | transistor | 336 | 0.9779 | -0.0171 [-0.0512, +0.0067] | 0.9243 | 0.5635 | 38/40 (95.0%) | 3/60 (5.0%) | 0.0% | 314.96 |

## Confirmatory Win Rule Verdict (`screw` and `grid`)

1. **Mean image AUROC >= +0.01 above v1**: PASS (336=0.9695 vs 224=0.9405, diff=+0.0290)
2. **Neither category > 0.01 below v1**: PASS (screw=+0.0178, grid=+0.0401)
3. **Median CPU inference time < 1.0s in each**: PASS (screw=0.5145s, grid=0.4018s)

**Verdict**: **v2 WINS**. Note: the 95% bootstrap interval includes 0 for screw, grid, so the difference is uncertain.

## Exploratory Check: `carpet` `metal_contamination/000.png`

- Detected under v2 (`input336`): **YES** (score=1.909475, threshold=1.641454).
