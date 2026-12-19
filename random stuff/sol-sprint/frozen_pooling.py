"""Probe the readout of a frozen relational SA2 layer and its transfer across signal strengths."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from relational_followup import CORRELATIONS, SEEDS, OffDiagonalSA2, base, data


@torch.no_grad()
def pooled_features(net, split):
    pools = {}
    pair_hits, confidence, agreements, pairs = [], [], [], []
    for start in range(0, len(split.y), 256):
        ids = np.arange(start, min(start + 256, len(split.y)))
        x, mask, _ = split.batch(ids)
        h = net.context(x, mask)
        native = split.native[ids]
        q, k, _ = net.qkv(x).chunk(3, dim=-1)
        scores = q @ k.transpose(1, 2)
        symmetric = (scores + scores.transpose(1, 2)) / 2
        upper = torch.triu_indices(x.shape[1], x.shape[1], offset=1)
        pair_scores = symmetric[:, upper[0], upper[1]]
        leaders, order = pair_scores.topk(2, dim=1)
        confidence.extend(((leaders[:, 0] - leaders[:, 1])
                           / pair_scores.std(1).clamp(min=1e-8)).tolist())
        best = order[:, 0]
        pair = upper[:, best].T
        directed = scores.masked_fill(torch.eye(x.shape[1], dtype=torch.bool), -torch.inf).argmax(2)
        rows = torch.arange(len(ids))
        first, second = pair.unbind(1)
        agreements.extend(((directed[rows, first] == second) & (directed[rows, second] == first)).tolist())
        pairs.extend(pair.tolist())
        pair_hits.extend(native.gather(1, pair).all(1).tolist())
        batch = {
            "original_weights": (net.weights(h, mask).unsqueeze(-1) * h).sum(1),
            "uniform": h.mean(1),
            "learned_pair": h.gather(1, pair.unsqueeze(-1).expand(-1, -1, h.size(-1))).mean(1),
            "oracle_pair": (h * native.unsqueeze(-1)).sum(1) / 2,
        }
        for name, features in batch.items():
            pools.setdefault(name, []).append(features)
    return ({name: torch.cat(features) for name, features in pools.items()},
            float(np.mean(pair_hits)), {"gap": np.asarray(confidence),
            "mutual": np.asarray(agreements), "pairs": np.asarray(pairs)})


def refit_head(x, labels):
    features = x.double()
    y = torch.from_numpy(labels).double()
    model = torch.nn.Linear(x.size(1), 1, dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    opt = torch.optim.LBFGS(model.parameters(), max_iter=75, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = model(features).squeeze(1)
        loss = torch.nn.functional.softplus(-y * logits).mean() + .001 * model.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return model


def score(logits, y):
    z = logits.detach().flatten().numpy()
    return {"accuracy": float(np.mean(np.sign(z) == y)),
            "log_loss": float(base.logloss_vec(z, y).mean())}


def run(job):
    train_correlation, seed, train_count, dev_count, epochs = job
    torch.set_num_threads(1)
    tr = data(train_count, 5000 + seed, train_correlation)
    model, _ = base.fit("SA2", .003, 0., tr, tr.y, seed, epochs=epochs, model=OffDiagonalSA2)
    model.eval()
    features, _, _ = pooled_features(model, tr)
    heads = {name: refit_head(x, tr.y) for name, x in features.items()}
    results = []
    for correlation in CORRELATIONS:
        dv = data(dev_count, 6000 + seed, correlation)
        x, pair_recovery, _ = pooled_features(model, dv)
        metrics = {name: score(heads[name](value.double()), dv.y) for name, value in x.items()}
        metrics["as_trained"] = score(model.w(x["original_weights"]), dv.y)
        results.append({"train_correlation": train_correlation, "dev_correlation": correlation,
                        "seed": seed, "learned_exact_pair_recovery": pair_recovery, "metrics": metrics})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--dev", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    jobs = [(r, seed, args.train, args.dev, args.epochs) for r, seed in product(CORRELATIONS[1:], SEEDS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for block in pool.map(run, jobs):
            rows.extend(block)
            print(f"Finished train correlation={block[0]['train_correlation']:.3f}, seed={block[0]['seed']}", flush=True)
    config = {"train": args.train, "dev": args.dev, "epochs": args.epochs, "seeds": SEEDS,
              "training_seed_offset": 5000, "development_seed_offset": 6000,
              "train_correlations": CORRELATIONS[1:], "development_correlations": CORRELATIONS,
              "head_l2": .001}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
