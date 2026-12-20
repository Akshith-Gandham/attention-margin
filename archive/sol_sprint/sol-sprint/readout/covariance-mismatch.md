# Three rounds on covariance mismatch

Four fresh seeds per comparison. Every learned model uses the same 25-epoch budget. Calibration is label-free and separate from evaluation.

## Round 1 · Matched versus mismatched unlabeled calibration

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| identity | 84.2% | 53.7% | 51.8% |
| matched | 90.7% | 54.6% | 51.3% |
| mismatched | 69.7% | 52.0% | 52.1% |
| mixed | 84.9% | 53.6% | 51.7% |

[Per-seed data](adaptive-4.json)

## Round 2 · Small target sample versus source shrinkage

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| none | 84.5% | 54.3% | 51.4% |
| source shrink | 84.5% | 54.5% | 51.6% |
| target 4 | 90.5% | 54.2% | 51.2% |
| target 4 shrink | 89.9% | 54.8% | 51.4% |
| target 64 | 90.0% | 53.5% | 51.7% |

[Per-seed data](adaptive-5.json)

## Round 3 · Adapt a frozen model at evaluation time

The source model stays frozen. Target whitening sees four unlabeled sequences. The alignment arm additionally knows which tokens are the same examples across source and target.

### Correlation 0.750, same

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| unchanged | 90.4% | 53.2% | 51.0% |
| target whitening | 82.9% | 53.4% | 51.7% |
| target whitening and alignment | 82.7% | 53.0% | 51.6% |

### Correlation 0.750, rescaled

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| unchanged | 53.3% | 51.5% | 51.2% |
| target whitening | 81.1% | 53.4% | 51.7% |
| target whitening and alignment | 82.7% | 53.0% | 51.6% |

### Correlation 0.750, rotated rescaled

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| unchanged | 50.8% | 50.4% | 50.9% |
| target whitening | 48.6% | 48.5% | 48.4% |
| target whitening and alignment | 82.7% | 53.0% | 51.6% |

### Correlation 0.941, same

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| unchanged | 96.4% | 54.1% | 51.1% |
| target whitening | 90.0% | 53.8% | 52.2% |
| target whitening and alignment | 90.0% | 54.4% | 52.1% |

### Correlation 0.941, rescaled

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| unchanged | 54.2% | 51.2% | 51.0% |
| target whitening | 88.6% | 54.4% | 52.1% |
| target whitening and alignment | 90.0% | 54.4% | 52.1% |

### Correlation 0.941, rotated rescaled

| Method | Intact | Break partner key | Move cue |
| --- | ---: | ---: | ---: |
| unchanged | 51.7% | 51.7% | 51.2% |
| target whitening | 47.6% | 48.4% | 47.3% |
| target whitening and alignment | 90.0% | 54.4% | 52.1% |

[Per-seed data](adaptive-6.json)

## Takeaways

Wrong-orientation whitening hurt in round 1. Shrinking the wrong covariance toward isotropic made it approximately neutral in round 2, while four matched sequences recovered the gain. In the frozen model, target whitening helped with a change of scales along shared axes but failed when a new rotation also changed directional correspondence. Four paired calibration sequences let an orthogonal fit restore that correspondence. The paired anchors are a stronger assumption than an unlabeled target-only sample. The no-shift control also shows a cost to adapting unnecessarily with a small calibration batch.
