# Evaluation Report v4: Real Biscuits, Phone Photos

## Summary Metrics

- **Image AUROC**: 0.9950
- **Learned Threshold**: 1.666819
- **Detections (TP / Defect)**: 20/20 (100.0%, 95% Wilson CI [83.9%, 100.0%])
- **False Alarms (FP / Good)**: 5/20 (25.0%, 95% Wilson CI [11.2%, 46.9%])
- **Learn Time**: 29.93s

## Detections by Damage Size

| Group | Detected | Total | Rate |
|---|---:|---:|---:|
| small | 10 | 10 | 100.0% |
| big | 10 | 10 | 100.0% |

## Misses and False Alarms

### Misses (Damaged Marked OK)
- None

### False Alarms (Good Marked DEFECT)
- `good/IMG20261230224218.jpg`: score=1.687766 (threshold=1.666819)
- `good/IMG20261230230457.jpg`: score=1.811595 (threshold=1.666819)
- `good/IMG20261230230805.jpg`: score=1.721956 (threshold=1.666819)
- `good/IMG20261230230838.jpg`: score=1.713931 (threshold=1.666819)
- `good/IMG20261230231141.jpg`: score=1.872636 (threshold=1.666819)

## Success Rule (`EVALUATION_PLAN_V4.md`)

1. **Image AUROC >= 0.85**: PASS (0.9950)
2. **Detections >= 16 of 20**: PASS (20/20)
3. **False Alarms <= 4 of 20**: FAIL (5/20)

**Overall Verdict**: **FAIL**
