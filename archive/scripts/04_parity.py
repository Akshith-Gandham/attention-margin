import argparse
import time

import numpy as np
import torch

from attnmargin.data import PlantedSpec, head_and_query, make_planted, score_argmax
from attnmargin.manifest import build_manifest, write_result
from attnmargin.metrics import attention_stats, cosine
from attnmargin.model import TrainConfig, train_gd
from attnmargin.svm import solve_att_svm

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True, choices=["cpu64", "cpu32", "gpu32"])
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=100000)
ap.add_argument("--rhos", type=float, nargs="+", default=[0.25, 1.0, 4.0])
ap.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
args = ap.parse_args()
device, dtype = {"cpu64": ("cpu", torch.float64), "cpu32": ("cpu", torch.float32),
                 "gpu32": ("cuda", torch.float32)}[args.arm]
SNAPS = tuple(s for s in (1000, 10000, 100000) if s <= args.steps)
t0 = time.time()
rows = []
for rho in args.rhos:
    for seed in args.seeds:
        spec = PlantedSpec.with_rho(48, 24, 96, rho)
        data = make_planted(spec, seed)
        test = make_planted(PlantedSpec.with_rho(2000, 24, 96, rho), 10_000_000 + seed)
        v, z = head_and_query(96)
        sp = solve_att_svm(data.X, z, data.q)
        ss = solve_att_svm(data.X, z, score_argmax(data.X, data.y, v))
        t1 = time.time()
        res = train_gd(data.X, data.y, v, TrainConfig(steps=args.steps, lr=2.0, snapshots=SNAPS),
                       device=device, dtype=dtype)
        row = {"rho": rho, "seed": seed, "train_seconds": time.time() - t1, "snaps": {}}
        for t, p in res.snapshots.items():
            st = attention_stats(data.X, p, data.q, data.y, v)
            st["F_test"] = attention_stats(test.X, p, test.q, test.y, v)["F"]
            st["cos_plant"] = cosine(p, sp.p) if sp.p is not None else float("nan")
            st["cos_score"] = cosine(p, ss.p) if ss.p is not None else float("nan")
            st["norm_p"] = float(np.linalg.norm(p))
            st["loss"] = res.losses[t]
            row["snaps"][str(t)] = st
        rows.append(row)
        print(args.arm, rho, seed, round(row["train_seconds"], 1), flush=True)
man = build_manifest(vars(args) | {"device": device}, args.seeds, time.time() - t0, device=args.arm)
man["dtype"] = str(dtype)
if device == "cuda":
    man["gpu"] = torch.cuda.get_device_name(0)
write_result(args.out, man, {"rows": rows})
