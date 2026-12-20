# Token-local cue control and doubled context

All arms train on 24 tokens, with the same epochs, optimizer, splits, and cue distribution. The 48-token evaluation appends 24 independent distractors to the same 24-token examples, preserving the original planted pair and coherent decoy. Four seeds per setting. The broadcast and contextual models have equal parameter counts. The token-local model is smaller.

| Planted correlation | Cue | Decoy training | Decoy evaluation | Tokens | Token-local accuracy | Broadcast accuracy | Contextual accuracy |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0.750 | 0 | no | no | 24 | 56.3% | 63.6% | 63.8% |
| 0.750 | 0 | no | no | 48 | 54.6% | 59.3% | 60.1% |
| 0.750 | 0 | no | yes | 24 | 56.5% | 62.7% | 62.7% |
| 0.750 | 0 | no | yes | 48 | 55.0% | 59.2% | 59.4% |
| 0.750 | 0 | yes | no | 24 | 56.3% | 62.9% | 62.8% |
| 0.750 | 0 | yes | no | 48 | 54.8% | 58.9% | 58.3% |
| 0.750 | 0 | yes | yes | 24 | 56.5% | 61.8% | 62.3% |
| 0.750 | 0 | yes | yes | 48 | 55.1% | 58.7% | 58.0% |
| 0.750 | 1.5 | no | no | 24 | 73.5% | 69.5% | 81.9% |
| 0.750 | 1.5 | no | no | 48 | 68.5% | 63.7% | 76.3% |
| 0.750 | 1.5 | no | yes | 24 | 74.1% | 68.9% | 80.5% |
| 0.750 | 1.5 | no | yes | 48 | 69.1% | 63.2% | 75.5% |
| 0.750 | 1.5 | yes | no | 24 | 73.5% | 68.7% | 79.1% |
| 0.750 | 1.5 | yes | no | 48 | 68.5% | 63.5% | 72.5% |
| 0.750 | 1.5 | yes | yes | 24 | 74.1% | 68.4% | 78.5% |
| 0.750 | 1.5 | yes | yes | 48 | 68.9% | 63.2% | 71.9% |
| 0.750 | 3 | no | no | 24 | 88.5% | 82.9% | 96.1% |
| 0.750 | 3 | no | no | 48 | 86.6% | 73.5% | 93.8% |
| 0.750 | 3 | no | yes | 24 | 88.6% | 82.3% | 95.7% |
| 0.750 | 3 | no | yes | 48 | 86.8% | 73.1% | 93.3% |
| 0.750 | 3 | yes | no | 24 | 88.2% | 82.9% | 94.3% |
| 0.750 | 3 | yes | no | 48 | 86.4% | 73.5% | 90.9% |
| 0.750 | 3 | yes | yes | 24 | 88.3% | 82.2% | 94.0% |
| 0.750 | 3 | yes | yes | 48 | 86.8% | 73.1% | 90.6% |
| 0.941 | 0 | no | no | 24 | 56.4% | 64.7% | 68.2% |
| 0.941 | 0 | no | no | 48 | 54.7% | 60.2% | 63.7% |
| 0.941 | 0 | no | yes | 24 | 56.7% | 64.3% | 66.4% |
| 0.941 | 0 | no | yes | 48 | 54.7% | 60.0% | 63.0% |
| 0.941 | 0 | yes | no | 24 | 56.3% | 64.4% | 68.1% |
| 0.941 | 0 | yes | no | 48 | 54.9% | 59.6% | 62.7% |
| 0.941 | 0 | yes | yes | 24 | 56.6% | 62.9% | 66.8% |
| 0.941 | 0 | yes | yes | 48 | 55.2% | 59.4% | 61.8% |
| 0.941 | 1.5 | no | no | 24 | 72.9% | 69.9% | 87.0% |
| 0.941 | 1.5 | no | no | 48 | 68.3% | 63.6% | 81.6% |
| 0.941 | 1.5 | no | yes | 24 | 73.9% | 69.2% | 84.8% |
| 0.941 | 1.5 | no | yes | 48 | 69.0% | 63.9% | 80.6% |
| 0.941 | 1.5 | yes | no | 24 | 72.9% | 70.3% | 84.7% |
| 0.941 | 1.5 | yes | no | 48 | 68.2% | 63.8% | 78.5% |
| 0.941 | 1.5 | yes | yes | 24 | 73.5% | 69.2% | 84.0% |
| 0.941 | 1.5 | yes | yes | 48 | 68.6% | 63.3% | 77.8% |
| 0.941 | 3 | no | no | 24 | 87.7% | 82.8% | 97.7% |
| 0.941 | 3 | no | no | 48 | 85.7% | 73.1% | 95.4% |
| 0.941 | 3 | no | yes | 24 | 87.9% | 81.8% | 96.8% |
| 0.941 | 3 | no | yes | 48 | 85.8% | 73.0% | 94.7% |
| 0.941 | 3 | yes | no | 24 | 87.7% | 82.8% | 96.6% |
| 0.941 | 3 | yes | no | 48 | 85.8% | 73.0% | 93.6% |
| 0.941 | 3 | yes | yes | 24 | 87.7% | 82.1% | 96.2% |
| 0.941 | 3 | yes | yes | 48 | 85.9% | 72.5% | 93.5% |

[Per-seed accuracy and log loss](cue-length-controls.json) · [Runner](../cue_length_controls.py)

## Interpretation

At strong planted correlation with a coherent decoy and a cue shift of 3, the token-local model reached **87.9%** at 24 tokens and **85.8%** at 48. Contextual attention reached **96.8%** and **94.7%**. The equal-parameter broadcast control reached **81.8%** and **73.0%**. The cue helps a token-local model considerably, while the contextual advantage in this setup survives the longer evaluation inputs.

At strong planted correlation without the cue, the same contextual model scored only 66.4% at 24 and 63.0% at 48. These are synthetic tests with a task-specific cue. The remaining result to check before transferring this design to text is the actual comparison with broadcast and the coherent-distractor diagnostic on Sol.
