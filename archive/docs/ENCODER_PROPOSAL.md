# Encoder proposal for Stage 2A (nothing downloaded yet)

Need: token-level contextual or static embeddings with d >= T so Att-SVM is generically feasible (2308.16898 Theorem 1), small enough for the 4 GB desktop GPU or the main CPU, permissive licence.

- **Primary: `sentence-transformers/all-MiniLM-L6-v2`.** 22M parameters, 384-d hidden states, 6 layers. Use last-layer token hidden states with T <= 64 tokens per sentence, so d = 384 >= T. Small, fast on CPU, widely used, Apache-2.0 according to my recollection.
- **Finance-domain check: `ProsusAI/finbert`.** 110M parameters, 768-d, BERT-base fine-tuned for financial sentiment. Same extraction. Licence per its model card, to be checked.
- Both come from the Hugging Face hub, which is outside PyPI and the PyTorch index. **Not downloaded.** Download only on the user's explicit yes, with the model card licence and file checksums recorded.
- Control to separate "the embedding matters" from "Att-SVM predicts attention": run the same pipeline on a random-projection of the same tokens (d = 384) and on one-hot tokens.
- Text data: a sentiment set for the positive control and a financial headline or sentence set with forward-return labels. Sources and licences to be checked in AMENDMENT 2.
