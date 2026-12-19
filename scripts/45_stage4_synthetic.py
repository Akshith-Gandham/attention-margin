"""Development-only positive controls for local and relational token selection."""
import argparse
from importlib import import_module
import time

import numpy as np
import torch

from attnmargin.manifest import build_manifest, write_result

stage4 = import_module("42_stage4a")
base = import_module("32_stage2a_train")


class Planted:
    def __init__(self, n, seed, task):
        rng = np.random.default_rng(seed)
        self.X = rng.standard_normal((n, 24, 32), dtype=np.float32)
        self.y = rng.choice(np.asarray([-1, 1], dtype=np.float32), n)
        self.mask = torch.ones((n, 24), dtype=torch.bool)
        chosen = np.argsort(rng.random((n, 24)), axis=1)[:, :2]
        ii = np.arange(n)[:, None]
        self.X[:, :, -1] = rng.choice([-1., 1.], (n, 24)) + .25 * self.X[:, :, -1]
        self.X[ii, chosen, -1] = self.y[:, None] + .25 * rng.standard_normal((n, 2))
        # Marginally the relational signal keys are standard Gaussian, like the distractors.
        if task == "relational":
            shared = rng.standard_normal((n, 1, 31), dtype=np.float32)
            self.X[ii, chosen, :-1] = .97 * shared + np.sqrt(1 - .97**2) * self.X[ii, chosen, :-1]
        else:
            self.X[ii, chosen, 0] += 3.
        self.native = torch.zeros_like(self.mask)
        self.native[ii, chosen] = True

    def batch(self, idx):
        return torch.from_numpy(self.X[idx]), self.mask[idx], idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("local", "relational"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=4096)
    ap.add_argument("--dev", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.monotonic()
    tr = Planted(args.train, 1000 + args.seed, args.task)
    dv = Planted(args.dev, 2000 + args.seed, args.task)
    out = {}
    oracle = torch.from_numpy(dv.X[:, :, -1]).masked_fill(~dv.native, 0).sum(1).numpy()
    out["oracle_acc"] = float(np.mean(np.sign(oracle) == dv.y))
    for arm in stage4.ARMS:
        model, _ = base.fit(arm, .003, 0., tr, tr.y, args.seed, epochs=args.epochs, model=stage4.ContextPool)
        logits = base.predict(model, dv)
        out[arm] = {"accuracy": float(np.mean(np.sign(logits) == dv.y)),
                    "logloss": float(base.logloss_vec(logits, dv.y).mean())}
        if arm != "M1":
            with torch.no_grad():
                masses = []
                for lo in range(0, len(dv.y), 256):
                    idx = np.arange(lo, min(lo + 256, len(dv.y)))
                    x, m, _ = dv.batch(idx)
                    masses.append((model.weights(model.context(x, m), m) * dv.native[idx]).sum(1).numpy())
                out[arm]["planted_mass"] = float(np.concatenate(masses).mean())
    write_result(args.out, build_manifest(vars(args), [args.seed], time.monotonic()-t0), out)


if __name__ == "__main__":
    main()
