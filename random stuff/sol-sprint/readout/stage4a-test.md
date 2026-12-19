## Stage 4a held-out comparisons

Positive log-loss gaps favor SA2. Intervals are the registered 99% sentence bootstrap.

| Encoder and dataset | Distractors | M1 − SA2 | M2 − SA2 | Broadcast − SA2 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM · SST-2 | 0 | -0.023 [-0.052, +0.005] | -0.043 [-0.066, -0.020] | -0.021 [-0.039, -0.005] |
| FinBERT · SST-2 | 0 | +0.021 [-0.007, +0.047] | -0.024 [-0.044, -0.005] | +0.002 [-0.010, +0.013] |
| FinBERT · Twitter Finance | 0 | +0.036 [+0.008, +0.064] | -0.031 [-0.053, -0.008] | +0.029 [+0.003, +0.055] |
| MiniLM · SST-2 | 64 | +0.010 [+0.001, +0.019] | +0.012 [-0.001, +0.024] | -0.011 [-0.025, +0.005] |
| FinBERT · SST-2 | 64 | +0.018 [-0.010, +0.045] | +0.012 [-0.016, +0.038] | +0.002 [-0.027, +0.031] |
| FinBERT · Twitter Finance | 64 | -0.001 [-0.012, +0.009] | +0.033 [+0.011, +0.054] | -0.007 [-0.029, +0.016] |

![Paired test log-loss gaps, 99% intervals, and registered prediction outcomes](../../../charts/stage4a-test.png)

- **P-4a1** missed (1 of 3 settings, 2 needed).
- **P-4a2** held (3 of 3 settings, 2 needed).
- **P-4a3** missed (0 of 3 settings, 2 needed).
