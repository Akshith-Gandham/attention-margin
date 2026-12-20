"""One Stage 4a cell/arm per job, with a separate dev-only mechanism evaluation."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from attnmargin.manifest import build_manifest, write_result

base = import_module("32_stage2a_train")
CELLS = (("E1", "sst2"), ("E2", "sst2"), ("E2", "tfn"))
ARMS = ("M1", "M2", "SA2", "broadcast")
KS = (0, 64)


class ContextPool(base.Net):
    def __init__(self, arm, d):
        super().__init__("M2" if arm in ("SA2", "broadcast") else arm, d)
        self.variant = arm
        if arm in ("SA2", "broadcast"):
            self.qkv = nn.Linear(d, 3 * 32, bias=False)
            self.project = nn.Linear(32, d, bias=False)

    def context(self, x, mask):
        if self.variant in ("M1", "M2"):
            return x
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.variant == "SA2":
            mixed = F.scaled_dot_product_attention(
                q[:, None], k[:, None], v[:, None], attn_mask=mask[:, None, None, :]
            ).squeeze(1)
        else:
            # Identical projections and residual, with one shared query per example.
            q = (q * mask.unsqueeze(-1)).sum(1, keepdim=True) / mask.sum(1)[:, None, None]
            mixed = F.scaled_dot_product_attention(
                q[:, None], k[:, None], v[:, None], attn_mask=mask[:, None, None, :]
            ).squeeze(1)
        return (x + self.project(mixed)) * mask.unsqueeze(-1)

    def forward(self, x, mask):
        return super().forward(self.context(x, mask), mask)


def diagnostics(net, split, device):
    """Paired dev predictions with split-local isolated and coherent distractors."""
    rng = np.random.default_rng(2)
    spans = rng.integers(1, len(split.y), size=(len(split.y), 4))
    sources = (np.arange(len(split.y))[:, None] + spans) % len(split.y)
    counts = np.asarray(split.M).sum(1)
    draws = (rng.random((len(split.y), 4, 16)) * counts[sources][..., None]).astype(int)
    metrics = {}
    net.eval()
    with torch.no_grad():
        for condition, size in (("clean", 0), ("isolated16", 16), ("isolated64", 64),
                                ("repeated64", 64), ("coherent64", 64)):
            rows = {}
            for lo in range(0, len(split.y), 128):
                ii = np.arange(lo, min(lo + 128, len(split.y)))
                native_x = (torch.from_numpy(split.X[ii].astype(np.float32)) - split.mu) / split.sd
                native_m = torch.from_numpy(split.M[ii])
                x, mask = native_x * native_m.unsqueeze(-1), native_m
                if size:
                    if condition == "coherent64":
                        dx = split.X[sources[ii, :, None], draws[ii]].reshape(len(ii), size, -1)
                    else:
                        indices = split.dist[ii, :16 if condition == "repeated64" else size]
                        if condition == "repeated64":
                            indices = np.tile(indices, (1, 4))
                        dx = split.pool[indices]
                    foreign_x = (torch.from_numpy(dx.astype(np.float32)) - split.mu) / split.sd
                    x = torch.cat((x, foreign_x), 1)
                    mask = torch.cat((mask, torch.ones((len(ii), size), dtype=torch.bool)), 1)
                x, mask = x.to(device), mask.to(device)
                native_mask = mask.clone()
                native_mask[:, native_m.shape[1]:] = False
                h = net.context(x, mask)
                logits = base.Net.forward(net, h, mask)
                removed = net(x * native_mask.unsqueeze(-1), native_mask)
                if net.arm == "M2":
                    weights = net.weights(h, mask)
                    pooling_masked = net.w((net.weights(h, native_mask).unsqueeze(-1) * h).sum(1)).squeeze(1)
                else:
                    weights = mask / mask.sum(1, keepdim=True)
                    pooling_masked = base.Net.forward(net, h * native_mask.unsqueeze(-1), native_mask)
                values = {
                    "loss": base.logloss_vec(logits.cpu().numpy(), split.y[ii]),
                    "native_only_loss": base.logloss_vec(removed.cpu().numpy(), split.y[ii]),
                    "native_pool_only_loss": base.logloss_vec(pooling_masked.cpu().numpy(), split.y[ii]),
                    "native_mass": (weights * native_mask).sum(1).cpu().numpy(),
                    "winner_native": native_mask.gather(1, weights.argmax(1, keepdim=True)).flatten().cpu().numpy(),
                }
                if size and net.arm == "M2":
                    scores = h @ net.p
                    v = net.w(h).squeeze(-1)
                    foreign = mask & ~native_mask
                    values.update({
                        "native_lse": scores.masked_fill(~native_mask, -torch.inf).logsumexp(1).cpu().numpy(),
                        "foreign_lse": scores.masked_fill(~foreign, -torch.inf).logsumexp(1).cpu().numpy(),
                        "max_foreign": scores.masked_fill(~foreign, -torch.inf).amax(1).cpu().numpy(),
                        "signed_foreign_value": ((weights * foreign * v).sum(1) * torch.as_tensor(split.y[ii], device=device)).cpu().numpy(),
                    })
                for key, value in values.items():
                    rows.setdefault(key, []).append(value)
            metrics.update({f"{condition}|{key}": np.concatenate(value) for key, value in rows.items()})
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "test", "diagnostic"))
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--cell", type=int, choices=range(len(CELLS)), help="Override cell for a device benchmark")
    parser.add_argument("--emb", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--pilot", action="store_true", help="One fit, at most two epochs, development only")
    args = parser.parse_args()
    tasks = [(cell, k, arm) for cell in CELLS for k in KS for arm in ARMS]
    if args.task not in range(len(tasks)):
        parser.error("task outside Stage 4a grid")
    if args.pilot and args.stage != "dev":
        parser.error("pilot mode is development only")
    (enc, ds), k, arm = tasks[args.task]
    if args.cell is not None:
        if not args.pilot:
            parser.error("--cell is for pilot benchmarks")
        enc, ds = CELLS[args.cell]
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    if args.device == "cuda":
        torch.set_float32_matmul_precision("highest")
    moments = base.moments(enc, ds, args.emb)

    def split(name, count, seed):
        return base.Split(enc, ds, name, count, *moments, seed, args.emb)

    prefix = args.out / f"{enc}-{ds}-k{k}-{arm}"
    fit_options = {"model": ContextPool, "device": args.device}
    seeds = list(range(3 if args.stage == "dev" else 10))
    if args.pilot:
        seeds = [0]
    config = {"encoder": enc, "dataset": ds, "k": k, "arm": arm, "stage": args.stage,
              "pilot": args.pilot, "embedding_source": args.emb}
    if args.stage == "dev":
        tr, dv = split("train", k, 1), split("dev", k, 2)
        grid = []
        for lr in base.LRS[:1] if args.pilot else base.LRS:
            for wd in base.WDS[:1] if args.pilot else base.WDS:
                histories = [base.fit(arm, lr, wd, tr, tr.y, s, va=dv,
                                      cap=2 if args.pilot else 40, **fit_options)[1] for s in seeds]
                grid.append({"lr": lr, "wd": wd, "loss": float(np.mean([min(h) for h in histories])),
                             "epochs": int(np.median([np.argmin(h)+1 for h in histories])),
                             "histories": histories})
        best = min(r["loss"] for r in grid)
        chosen = min((r for r in grid if r["loss"] <= best + 1e-4), key=lambda r: (r["lr"], r["wd"]))
        output = {"grid": grid, "chosen": chosen}
    else:
        dev = json.loads(prefix.with_suffix(".dev.json").read_text())
        if dev["manifest"]["config"]["pilot"]:
            parser.error("refits require a full development grid")
        chosen = dev["metrics"]["chosen"]
        if args.stage == "test":
            train, assess = split("traindev", k, 5), split("test", k, 3)
        else:
            seeds = list(range(3))
            train, assess = split("train", k, 1), split("dev", 64, 2)
        arrays = {}
        for seed in seeds:
            net, _ = base.fit(arm, chosen["lr"], chosen["wd"], train, train.y, seed,
                              epochs=chosen["epochs"], **fit_options)
            rows = ({"loss": base.logloss_vec(base.predict(net, assess), assess.y)}
                    if args.stage == "test" else diagnostics(net, assess, args.device))
            for key, value in rows.items():
                arrays.setdefault(key, []).append(value)
        np.savez_compressed(prefix.with_suffix(f".{args.stage}.npz"), **arrays)
        output = {key: float(np.mean(value)) for key, value in arrays.items()}
    write_result(prefix.with_suffix(f".{'pilot' if args.pilot else args.stage}.json"),
                 build_manifest(config, seeds, time.monotonic() - start, device=args.device), output)


if __name__ == "__main__":
    main()
