# Evaluation Report v5: Changed Conditions and Fewer Photos

## Verdict (`EVALUATION_PLAN_V5.md`)

1. **Capsule changed FAR <= 20% and >= 10 pts lower**: PASS (current=27.6%, new=15.3%, gain=+12.3 pts)
2. **Metal nut changed FAR <= 20% and <= +2 pts vs current**: PASS (current=5.6%, new=4.5%, delta=-1.1 pts)
3. **Unchanged detection drop <= 5 pts mean and <= 10 pts each**: PASS (mean drop=-2.4 pts; capsule=-4.2 pts, metal_nut=-0.6 pts)
4. **Unchanged AUROC drop <= 0.01 mean**: PASS (mean drop=-0.0048; capsule=-0.0073, metal_nut=-0.0023)

**Overall Verdict**: **PASS**

## Smallest Passing Photo Count (10, 20, 40)

- **current**: no count passed
- **new**: no count passed

## Product: `capsule` (Sizes x Versions)

| Size | Version | Unch AUROC | Unch Detection | Unch FAR | Chg FAR | Chg Detection | Learn (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | current | 0.8030 (0.6822 to 0.8637) | 44.6% (4.6% to 78.0%) | 18.8% (0.0% to 41.0%) | 31.1% (0.0% to 63.3%) | 48.4% (4.8% to 81.7%) | 0.61 (0.53 to 0.73) |
| 5 | new | 0.8034 (0.6959 to 0.8678) | 34.7% (3.7% to 61.5%) | 10.6% (0.0% to 36.1%) | 12.3% (0.0% to 33.4%) | 34.4% (3.2% to 60.3%) | 4.73 (4.05 to 5.63) |
| 10 | current | 0.8491 (0.7523 to 0.9044) | 55.0% (45.9% to 65.1%) | 12.3% (4.8% to 31.3%) | 22.7% (4.8% to 46.4%) | 58.9% (48.2% to 72.5%) | 2.28 (1.86 to 2.72) |
| 10 | new | 0.8615 (0.7654 to 0.9133) | 46.4% (32.1% to 59.6%) | 8.0% (1.2% to 24.1%) | 8.5% (0.9% to 24.7%) | 45.3% (30.5% to 60.3%) | 18.65 (16.24 to 22.60) |
| 20 | current | 0.8831 (0.8407 to 0.9210) | 60.9% (36.7% to 83.5%) | 14.0% (2.4% to 27.7%) | 27.6% (4.5% to 48.2%) | 66.3% (39.2% to 89.0%) | 12.20 (10.71 to 13.87) |
| 20 | new | 0.8904 (0.8504 to 0.9261) | 65.1% (51.4% to 83.5%) | 13.0% (2.4% to 25.3%) | 15.3% (3.6% to 30.1%) | 63.1% (50.0% to 81.4%) | 73.18 (66.40 to 81.63) |
| 40 | current | 0.9282 (0.9006 to 0.9547) | 67.9% (51.4% to 82.6%) | 7.7% (1.2% to 18.1%) | 30.3% (4.8% to 46.1%) | 74.5% (53.0% to 87.8%) | 52.78 (47.12 to 58.65) |
| 40 | new | 0.9323 (0.9039 to 0.9555) | 67.9% (49.5% to 77.1%) | 6.7% (1.2% to 12.0%) | 7.9% (1.2% to 13.3%) | 64.8% (45.9% to 74.5%) | 288.84 (271.43 to 312.02) |

### `capsule` at Size 20: False Alarms by Change & `test/good` Only

| Version | `test/good` Only Unch FAR | FAR darker | FAR brighter | FAR blur | FAR rotate |
|---|---:|---:|---:|---:|---:|
| current | 18.3% | 12.5% | 61.2% | 15.7% | 21.0% |
| new | 16.5% | 11.6% | 25.3% | 11.3% | 13.0% |

### `capsule` at Size 20: Unchanged Detections by Defect Type (Summed Over 5 Seeds)

| Version | crack | faulty_imprint | poke | scratch | squeeze |
|---|---:|---:|---:|---:|---:|
| current | 82/115 | 47/110 | 61/105 | 47/115 | 95/100 |
| new | 87/115 | 53/110 | 67/105 | 51/115 | 97/100 |

### `capsule` at Size 20: Per-Seed Details

| Version | Seed | Threshold | Unch AUROC | Unch Detection | Unch FAR | Chg FAR |
|---|---:|---:|---:|---:|---:|---:|
| current | 42 | 2.287236 | 0.8836 | 40/109 (36.7%) | 2/83 (2.4%) | 4.5% |
| current | 43 | 2.157901 | 0.9210 | 50/109 (45.9%) | 2/83 (2.4%) | 4.8% |
| current | 44 | 1.795485 | 0.9078 | 83/109 (76.1%) | 13/83 (15.7%) | 40.4% |
| current | 45 | 1.967220 | 0.8407 | 68/109 (62.4%) | 18/83 (21.7%) | 40.1% |
| current | 46 | 1.746543 | 0.8626 | 91/109 (83.5%) | 23/83 (27.7%) | 48.2% |
| new | 42 | 2.092050 | 0.8990 | 58/109 (53.2%) | 4/83 (4.8%) | 6.0% |
| new | 43 | 2.156452 | 0.9261 | 56/109 (51.4%) | 2/83 (2.4%) | 3.6% |
| new | 44 | 1.811934 | 0.9156 | 90/109 (82.6%) | 13/83 (15.7%) | 21.1% |
| new | 45 | 2.079850 | 0.8504 | 60/109 (55.0%) | 14/83 (16.9%) | 15.7% |
| new | 46 | 1.826100 | 0.8611 | 91/109 (83.5%) | 21/83 (25.3%) | 30.1% |

## Product: `metal_nut` (Sizes x Versions)

| Size | Version | Unch AUROC | Unch Detection | Unch FAR | Chg FAR | Chg Detection | Learn (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | current | 0.9312 (0.9052 to 0.9515) | 62.2% (16.1% to 90.3%) | 6.8% (0.0% to 29.3%) | 7.6% (0.0% to 30.5%) | 60.8% (15.9% to 90.6%) | 0.57 (0.55 to 0.61) |
| 5 | new | 0.9357 (0.9142 to 0.9559) | 57.2% (11.8% to 89.2%) | 5.9% (0.0% to 24.4%) | 5.8% (0.0% to 24.4%) | 54.1% (10.8% to 87.4%) | 4.17 (4.06 to 4.44) |
| 10 | current | 0.9618 (0.9242 to 0.9757) | 90.3% (83.9% to 98.9%) | 14.6% (0.0% to 31.7%) | 16.6% (0.9% to 34.5%) | 90.8% (83.3% to 98.7%) | 1.97 (1.82 to 2.43) |
| 10 | new | 0.9687 (0.9342 to 0.9822) | 89.7% (84.9% to 98.9%) | 9.8% (0.0% to 29.3%) | 11.2% (0.9% to 29.9%) | 88.9% (82.8% to 97.8%) | 16.52 (15.84 to 18.35) |
| 20 | current | 0.9854 (0.9802 to 0.9921) | 94.4% (90.3% to 97.8%) | 3.7% (0.0% to 6.1%) | 5.6% (1.2% to 8.5%) | 94.4% (91.1% to 97.0%) | 11.00 (10.68 to 11.88) |
| 20 | new | 0.9876 (0.9807 to 0.9907) | 95.1% (93.5% to 96.8%) | 4.4% (3.7% to 4.9%) | 4.5% (2.4% to 5.8%) | 95.3% (93.3% to 97.3%) | 70.54 (67.22 to 76.15) |
| 40 | current | 0.9893 (0.9878 to 0.9915) | 96.8% (95.7% to 97.8%) | 6.1% (3.7% to 8.5%) | 6.7% (5.5% to 10.7%) | 97.1% (95.7% to 97.8%) | 49.25 (46.75 to 52.18) |
| 40 | new | 0.9926 (0.9908 to 0.9941) | 97.4% (96.8% to 97.8%) | 2.7% (1.2% to 4.9%) | 4.0% (2.7% to 5.5%) | 96.6% (95.4% to 97.6%) | 282.93 (271.31 to 300.31) |

### `metal_nut` at Size 20: False Alarms by Change & `test/good` Only

| Version | `test/good` Only Unch FAR | FAR darker | FAR brighter | FAR blur | FAR rotate |
|---|---:|---:|---:|---:|---:|
| current | 4.5% | 3.2% | 5.6% | 9.3% | 4.4% |
| new | 10.0% | 2.7% | 4.9% | 7.1% | 3.4% |

### `metal_nut` at Size 20: Unchanged Detections by Defect Type (Summed Over 5 Seeds)

| Version | bent | color | flip | scratch |
|---|---:|---:|---:|---:|
| current | 122/125 | 102/110 | 115/115 | 100/115 |
| new | 121/125 | 102/110 | 115/115 | 104/115 |

### `metal_nut` at Size 20: Per-Seed Details

| Version | Seed | Threshold | Unch AUROC | Unch Detection | Unch FAR | Chg FAR |
|---|---:|---:|---:|---:|---:|---:|
| current | 42 | 2.623968 | 0.9822 | 88/93 (94.6%) | 4/82 (4.9%) | 6.4% |
| current | 43 | 2.680477 | 0.9921 | 88/93 (94.6%) | 2/82 (2.4%) | 3.7% |
| current | 44 | 2.699006 | 0.9802 | 88/93 (94.6%) | 4/82 (4.9%) | 8.2% |
| current | 45 | 2.658489 | 0.9866 | 91/93 (97.8%) | 5/82 (6.1%) | 8.5% |
| current | 46 | 2.753172 | 0.9857 | 84/93 (90.3%) | 0/82 (0.0%) | 1.2% |
| new | 42 | 2.634180 | 0.9882 | 87/93 (93.5%) | 4/82 (4.9%) | 5.8% |
| new | 43 | 2.647176 | 0.9907 | 90/93 (96.8%) | 4/82 (4.9%) | 4.3% |
| new | 44 | 2.733184 | 0.9807 | 87/93 (93.5%) | 3/82 (3.7%) | 5.2% |
| new | 45 | 2.673448 | 0.9899 | 90/93 (96.8%) | 4/82 (4.9%) | 4.9% |
| new | 46 | 2.688808 | 0.9887 | 88/93 (94.6%) | 3/82 (3.7%) | 2.4% |

Note: The image changes in this test are made by software and are not the same as real changes in light, focus, or camera position.
