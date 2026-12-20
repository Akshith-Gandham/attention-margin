from pathlib import Path

import numpy as np

EMB = Path("cache/stage2a/emb")
OUT = Path("cache/stage2a/npy")
OUT.mkdir(exist_ok=True)
for enc in ("E1", "E2", "E0"):
    for ds in ("sst2", "fpb", "tfn"):
        parts = {}
        for sp in ("train", "dev", "test"):
            z = np.load(EMB / f"{enc}_{ds}_{sp}.npz")
            parts[sp] = (z["X"], z["M"], z["y"])
        parts["traindev"] = tuple(np.concatenate([parts["train"][i], parts["dev"][i]]) for i in range(3))
        for sp, (X, M, y) in parts.items():
            np.save(OUT / f"{enc}_{ds}_{sp}_X.npy", X)
            np.save(OUT / f"{enc}_{ds}_{sp}_M.npy", M)
            np.save(OUT / f"{enc}_{ds}_{sp}_y.npy", y)
            np.save(OUT / f"{enc}_{ds}_{sp}_pool.npy", X[M])
        print(enc, ds, flush=True)
