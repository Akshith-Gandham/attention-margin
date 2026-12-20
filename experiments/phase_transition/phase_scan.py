import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import time
from multiprocessing import Pool

import numpy as np

from attnmargin.data import PlantedSpec, make_planted
from attnmargin.manifest import build_manifest, write_result
from attnmargin.svm import constraint_matrix, is_feasible

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, required=True)
ap.add_argument("--d", type=int, required=True)
ap.add_argument("--rho", type=float, default=0.0)
ap.add_argument("--alphas", type=float, nargs="+", required=True)
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--seed0", type=int, default=0)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--out", required=True)
args = ap.parse_args()


def run(job):
    ia, alpha, rep = job
    n = max(1, int(round(alpha * args.d)))
    spec = PlantedSpec.with_rho(n, args.T, args.d, args.rho)
    data = make_planted(spec, args.seed0 + 100003 * ia + rep)
    return ia, rep, is_feasible(constraint_matrix(data.X, data.q)), n


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(ia, a, r) for ia, a in enumerate(args.alphas) for r in range(args.reps)]
    with Pool(args.workers) as pool:
        res = pool.map(run, jobs, chunksize=4)
    frac, ns = [], []
    for ia in range(len(args.alphas)):
        v = [x[2] for x in res if x[0] == ia]
        frac.append(float(np.mean(v)))
        ns.append(next(x[3] for x in res if x[0] == ia))
    flags = {str(ia): [bool(x[2]) for x in sorted(res) if x[0] == ia] for ia in range(len(args.alphas))}
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    man = build_manifest(cfg, [args.seed0], time.time() - t0)
    write_result(args.out, man, {"alphas": args.alphas, "n": ns, "frac": frac, "flags": flags})
    print("alpha (n/d) -> feasible fraction")
    for a, n, f in zip(args.alphas, ns, frac):
        print(round(a, 3), n, round(f, 3))
    print(round(time.time() - t0, 1), "s")
