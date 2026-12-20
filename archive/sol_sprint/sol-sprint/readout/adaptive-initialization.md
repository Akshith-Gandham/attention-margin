# Three adaptive initialization experiments

All results use the one-cued-token synthetic task and fixed 25-epoch training. Each iteration uses four fresh seeds at each signal strength. Model comparisons within an iteration are paired.

## 1. Initialization without known coordinates

| Correlation | Method | Intact | Break partner key | Move cue |
| ---: | --- | ---: | ---: | ---: |
| 0.750 | random | 71.5% | 53.7% | 52.2% |
| 0.750 | identity | 88.4% | 53.6% | 50.6% |
| 0.750 | whitened | 88.4% | 53.8% | 50.7% |
| 0.750 | known keys | 87.2% | 53.6% | 51.1% |
| 0.941 | random | 83.5% | 52.9% | 50.9% |
| 0.941 | identity | 92.5% | 53.3% | 50.8% |
| 0.941 | whitened | 92.4% | 53.4% | 50.6% |
| 0.941 | known keys | 91.8% | 53.8% | 51.1% |

[Per-seed accuracy and log loss](adaptive-1.json)

## 2. Rotated, anisotropic inputs

| Correlation | Method | Intact | Break partner key | Move cue |
| ---: | --- | ---: | ---: | ---: |
| 0.750 | distorted random | 59.9% | 54.4% | 54.3% |
| 0.750 | distorted identity | 84.5% | 54.5% | 51.5% |
| 0.750 | distorted weight whitening | 87.6% | 54.4% | 50.8% |
| 0.750 | input whitening | 88.9% | 54.3% | 51.2% |
| 0.941 | distorted random | 73.1% | 54.3% | 53.3% |
| 0.941 | distorted identity | 92.2% | 54.4% | 51.3% |
| 0.941 | distorted weight whitening | 94.7% | 53.7% | 50.7% |
| 0.941 | input whitening | 95.7% | 54.3% | 51.4% |

[Per-seed accuracy and log loss](adaptive-2.json)

## 3. Unlabeled whitening budget

| Correlation | Method | Intact | Break partner key | Move cue |
| ---: | --- | ---: | ---: | ---: |
| 0.750 | none | 81.8% | 54.1% | 51.8% |
| 0.750 | task 16 | 89.7% | 53.9% | 51.4% |
| 0.750 | task 64 | 89.6% | 54.1% | 51.4% |
| 0.750 | task 4096 | 90.2% | 54.1% | 51.4% |
| 0.750 | gaussian 64 | 91.2% | 54.6% | 51.2% |
| 0.941 | none | 92.3% | 54.0% | 51.4% |
| 0.941 | task 16 | 96.0% | 54.4% | 51.4% |
| 0.941 | task 64 | 95.9% | 54.5% | 51.3% |
| 0.941 | task 4096 | 95.8% | 54.3% | 51.5% |
| 0.941 | gaussian 64 | 96.8% | 54.5% | 51.2% |

[Per-seed accuracy and log loss](adaptive-3.json)

## What survived all three rounds

Identity initialization matched coordinate-aware initialization in the undistorted task. After the common rotation and anisotropic rescaling, input whitening performed best in iteration 2. In iteration 3, 16 independent unlabeled task sequences were enough to approach the 4,096-sequence estimate, and independent Gaussian tokens passed through the same distortion also worked. This points to correcting the shared covariance distortion. The Gaussian comparison assumes the unrelated tokens share that same distortion. Each iteration used fresh model seeds, so compare methods within each table.

The intervention results persisted after whitening. Breaking the partner's key while preserving its predictive value dropped accuracy to about 54%. Moving the cue dropped it to about 51%.
