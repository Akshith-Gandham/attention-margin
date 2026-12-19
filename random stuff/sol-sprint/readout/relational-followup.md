# Relational synthetic follow-up

Nine exploratory runs on fresh synthetic development seeds. Each setting uses three seeds, 4,096 train examples and 2,048 development examples per seed, and 25 Adam epochs. The first 31 coordinates determine token similarity. The last coordinate carries the value.

| Planted key correlation | Method | Accuracy | Exact pair recovery | Top context key is the other planted token | Mean planted pooling mass |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.500 | Fixed cosine pair | 77.9% | 54.8% | — | — |
| 0.500 | SA2 | 59.0% | 1.3% | 4.8% | 8.3% |
| 0.500 | SA2 without self-links | 59.5% | 1.1% | 13.9% | 8.4% |
| 0.750 | Fixed cosine pair | 99.4% | 98.9% | — | — |
| 0.750 | SA2 | 59.0% | 2.1% | 7.6% | 8.1% |
| 0.750 | SA2 without self-links | 70.2% | 5.5% | 76.8% | 8.9% |
| 0.941 | Fixed cosine pair | 100.0% | 100.0% | — | — |
| 0.941 | SA2 | 59.6% | 3.4% | 13.8% | 8.2% |
| 0.941 | SA2 without self-links | 81.6% | 12.9% | 95.9% | 8.8% |

For the learned arms, exact pair recovery means the two highest final pooling weights fall on the two planted tokens. The context metric measures how often the other member of the pair is the highest-scoring context key for a planted query. The fixed selector uses task knowledge and selects exactly two tokens.

[Per-seed values](relational-followup.json) · [Runner](../relational_followup.py)

## Interpretation

Removing self-links increased partner matching and accuracy in every seed at correlations 0.75 and 0.941. At 0.941, the masked model sent planted queries to their partners about 96% of the time, yet its final pooling picked both planted tokens only about 13% of the time. This separates finding the matching partner inside the contextual layer from selecting both planted positions at the final readout. Since the contextual layer can move value information, the low pooling recovery alone cannot establish what causes the remaining accuracy gap.

At correlation 0.50, both learned variants were close in accuracy and had near-uniform planted pooling mass. The fixed cosine selector still recovered more than half of the pairs. The fixed selector has privileged knowledge of which coordinates represent keys, so it is a task-structure reference. These comparisons use the same fixed optimizer and training budget across the two learned arms.
