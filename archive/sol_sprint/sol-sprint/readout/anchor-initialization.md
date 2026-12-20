# Longer training versus similarity initialization

Six seeds per signal strength. Four were chosen from previous difficult runs and two are fresh. The comparison is paired: the same examples and base random seed are used for all three training treatments. Similarity initialization aligns query and key projections on the non-cue, non-value coordinates and then trains normally. It supplies task structure.

| Correlation | Training | Intact accuracy | Break partner key | Move cue |
| ---: | --- | ---: | ---: | ---: |
| 0.750 | random_25 | 53.8% | 53.7% | 53.3% |
| 0.750 | random_75 | 52.9% | 52.3% | 51.7% |
| 0.750 | similarity_25 | 87.4% | 54.5% | 51.4% |
| 0.941 | random_25 | 68.4% | 53.9% | 52.1% |
| 0.941 | random_75 | 69.8% | 53.0% | 51.8% |
| 0.941 | similarity_25 | 91.3% | 54.0% | 51.5% |

[Per-seed accuracy and log loss](anchor-initialization.json) · [Runner](../anchor_initialization.py)

## Interpretation

Similarity initialization improved intact accuracy in every tested seed at correlation 0.75 and rescued the weakest seeds at correlation 0.941. Extending random initialization from 25 to 75 epochs yielded only a small mean gain at strong correlation and none at medium correlation. Breaking the partner relationship or moving the cue eliminated the warm start's advantage. The warm start uses known coordinates, so this supports an optimization explanation in the planted setup rather than a general-purpose initialization recommendation.
