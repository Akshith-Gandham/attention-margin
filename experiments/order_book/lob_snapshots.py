import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("../lobreplay/src").resolve()))
from lobreplay.refbook import BUY, SELL, RefBook

EV = Path("../lobreplay/data/events")
OUT = Path("cache/stage2c")
OUT.mkdir(parents=True, exist_ok=True)
DAYS = ["01302019", "03272019", "07302019", "08302019", "10302019", "12302019", "01302020"]
TICK = ["AAPL", "MSFT", "INTC", "AMZN", "GOOGL"]
OPEN_NS, CLOSE_NS = int(9.75 * 3.6e12), int(15.75 * 3.6e12)
STRIDE, L = 8, 5
KINDS = frozenset(ord(c) for c in "AFECXDU")
K_A, K_F, K_E, K_C, K_X, K_D, K_U = (ord(c) for c in "AFECXDU")


def run(job):
    day, tk = job
    t0 = time.time()
    meta = json.load(open(EV / f"{day}.json"))
    loc = meta["locates"][tk]
    ev = np.load(EV / f"{day}.npy", mmap_mode="r")
    sel = np.asarray(ev["loc"]) == loc
    ev = np.asarray(ev[sel])
    ts, kind, ref, ref2 = ev["ts"].tolist(), ev["kind"].tolist(), ev["ref"].tolist(), ev["ref2"].tolist()
    sh, px, side = ev["shares"].tolist(), ev["price"].tolist(), ev["side"].tolist()
    book = RefBook()
    n_msg = 0
    snaps, mids, valid, tss = [], [], [], []
    for i in range(len(ts)):
        k = kind[i]
        if k not in KINDS:
            continue
        r = ref[i]
        if k == K_A or k == K_F:
            book.add(r, BUY if side[i] == 66 else SELL, px[i], sh[i])
        elif k == K_E or k == K_C or k == K_X:
            book.reduce(r, sh[i])
        elif k == K_D:
            book.delete(r)
        else:
            book.replace(r, ref2[i], sh[i], px[i])
        if ts[i] < OPEN_NS:
            continue
        if ts[i] >= CLOSE_NS:
            break
        n_msg += 1
        if n_msg % STRIDE:
            continue
        bids, asks = book.top(L)
        ok = len(bids) == L and len(asks) == L and not book.crossed()
        if ok:
            mid = 0.5 * (bids[0][0] + asks[0][0])
            row = [(b[0] - mid) / 100.0 for b in bids] + [(a[0] - mid) / 100.0 for a in asks] + \
                  [np.log1p(b[1]) for b in bids] + [np.log1p(a[1]) for a in asks]
            snaps.append(row)
            mids.append(mid / 100.0)
        else:
            snaps.append([0.0] * (4 * L))
            mids.append(np.nan)
        valid.append(ok)
        tss.append(ts[i])
    np.savez(OUT / f"{day}_{tk}.npz", S=np.asarray(snaps, dtype=np.float32), mid=np.asarray(mids, dtype=np.float64), valid=np.asarray(valid), ts=np.asarray(tss, dtype=np.int64))
    return day, tk, len(snaps), int(np.sum(valid)), round(time.time() - t0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(d, t) for d in DAYS for t in TICK]
    sums = {}
    for d in DAYS:
        sums[d] = hashlib.sha256(open(EV / f"{d}.json", "rb").read()).hexdigest()
    with Pool(a.workers) as p:
        for r in p.imap_unordered(run, jobs):
            print(*r, flush=True)
    json.dump({"stride": STRIDE, "levels": L, "open_ns": OPEN_NS, "close_ns": CLOSE_NS, "event_json_sha256": sums}, open(OUT / "meta.json", "w"), indent=1)
