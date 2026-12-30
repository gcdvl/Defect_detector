# Evaluation Report v3: Learning `hazelnut` From 40 Good Photos

## Per-Seed Results

| Seed | Image AUROC | Detections (TP/Defect) | False Alarms (FP/Good) | Learn Time (s) | Median Check Time (ms) |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.9979 | 68/70 (97.1%) | 1/40 (2.5%) | 48.88 | 36.25 |
| 43 | 1.0000 | 67/70 (95.7%) | 0/40 (0.0%) | 52.77 | 36.16 |
| 44 | 0.9982 | 67/70 (95.7%) | 0/40 (0.0%) | 48.71 | 35.73 |
| 45 | 0.9950 | 66/70 (94.3%) | 0/40 (0.0%) | 49.13 | 39.83 |
| 46 | 0.9979 | 66/70 (94.3%) | 1/40 (2.5%) | 61.36 | 40.84 |

## Summary Across Seeds (Mean / Min / Max)

| Metric | Mean | Min | Max |
|---|---:|---:|---:|
| Image AUROC | 0.9978 | 0.9950 | 1.0000 |
| Recall (Detections) | 95.4% | 94.3% | 97.1% |
| False Alarm Rate | 1.0% | 0.0% | 2.5% |

## Detections by Defect Type

| Seed | crack | cut | hole | print |
|---:|---:|---:|---:|---:|
| 42 | 17/18 | 16/17 | 18/18 | 17/17 |
| 43 | 18/18 | 14/17 | 18/18 | 17/17 |
| 44 | 17/18 | 15/17 | 18/18 | 17/17 |
| 45 | 17/18 | 14/17 | 18/18 | 17/17 |
| 46 | 17/18 | 14/17 | 18/18 | 17/17 |

## Success Rule (`EVALUATION_PLAN_V3.md`)

1. **Mean Image AUROC >= 0.90**: PASS (0.9978)
2. **Mean Recall >= 80.0%**: PASS (95.4%)
3. **Mean False Alarm Rate <= 20.0%**: PASS (1.0%)

**Overall Verdict**: **PASS**
