# Stage 4a development scores

These are the selected development losses from the 24 completed Sol tuning tasks in array `4588687`. They were used to choose hyperparameters. The independent held-out scorecard and three-seed diagnostic are complete; see the [combined Stage 4a readout](README.md#stage-4a-held-out-comparison).

| Encoder · dataset | Distractors | Mean pooling | One-layer attention | SA2 | Broadcast |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniLM · SST-2 | 0 | 0.371 | 0.351 | 0.346 | 0.344 |
| MiniLM · SST-2 | 64 | 0.581 | 0.584 | 0.576 | 0.569 |
| FinBERT · SST-2 | 0 | 0.353 | 0.338 | 0.338 | 0.341 |
| FinBERT · SST-2 | 64 | 0.549 | 0.546 | 0.510 | 0.496 |
| FinBERT · Twitter Finance | 0 | 0.338 | 0.297 | 0.325 | 0.341 |
| FinBERT · Twitter Finance | 64 | 0.434 | 0.437 | 0.440 | 0.423 |

Broadcast had the lowest tuned development loss in all three 64-distractor settings. This early result makes the broadcast comparison central to interpreting the held-out scorecard.
