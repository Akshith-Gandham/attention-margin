# One-cued-token interventions

The cue marks a planted anchor with a label-independent value. Only the uncued partner carries the class value. Each sequence also contains an unrelated coherent decoy pair. The three learned models train on intact examples and use the same held-out examples across interventions. Every intervention preserves token count.

| Planted correlation | Intervention | Token-local accuracy | Broadcast accuracy | Contextual accuracy | Cue + cosine reference accuracy | Reference recovered original partner |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.750 | intact | 54.0% | 54.4% | 56.3% | 92.1% | 84.2% |
| 0.750 | break_partner_key | 54.0% | 54.0% | 55.2% | 52.0% | 4.5% |
| 0.750 | replace_partner | 50.0% | 50.6% | 51.5% | 49.8% | 4.5% |
| 0.750 | move_cue | 53.9% | 54.2% | 54.3% | 50.4% | 1.2% |
| 0.750 | drop_cue | 53.8% | 54.2% | 54.5% | 53.8% | 6.8% |
| 0.941 | intact | 54.7% | 54.3% | 74.2% | 92.2% | 84.2% |
| 0.941 | break_partner_key | 54.6% | 54.0% | 53.8% | 53.2% | 4.4% |
| 0.941 | replace_partner | 50.3% | 50.1% | 50.1% | 51.0% | 4.4% |
| 0.941 | move_cue | 54.9% | 54.4% | 52.8% | 50.3% | 1.0% |
| 0.941 | drop_cue | 54.7% | 54.5% | 55.4% | 53.2% | 5.3% |

The key-break intervention leaves the predictive value intact. Replacement changes both the partner's key and its value. Cue movement relocates only the cue to one token of the decoy pair. The reference knows the cue coordinate and retrieves the most similar remaining token using cosine similarity over the other key coordinates.

[Per-seed results](anchor-interventions.json) · [Runner](../anchor_interventions.py)

## Interpretation

At strong correlation, contextual accuracy reached 74.2%, against 54.3% for the parameter-matched broadcast model and 54.7% for the token-local model. Contextual accuracy dropped to 53.8% when only the partner key was replaced, despite the label-bearing partner value remaining in the input. Moving the cue to the decoy reduced it to 52.8%. Together, these interventions support cue-guided partner use in this synthetic setting. At correlation 0.75 the contextual model reached only 56.3%, while the fixed cue-plus-cosine reference reached 92.1%, so substantial learnable performance remains open.

## Eight fresh-seed replication

At correlation 0.941, the contextual model averaged **86.3%** on intact sequences across eight new seeds. Six seeds exceeded 90%, one reached 75.9%, and one reached 54.5%. Replacing only the partner key reduced mean accuracy to **54.2%**, and moving the cue reduced it to **51.6%**. At correlation 0.75, mean intact accuracy was **59.4%**. These results reproduce the effect of breaking the partner relation and show that learning success varies substantially by seed. [Fresh-seed results](anchor-replication.json)
