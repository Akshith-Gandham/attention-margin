import time


def imap_log(pool, fn, jobs, label):
    jobs = list(jobs)
    n = len(jobs)
    step = max(1, n // 20)
    t0 = time.time()
    out = []
    for i, r in enumerate(pool.imap(fn, jobs, 1), 1):
        out.append(r)
        if i % step == 0 or i == n:
            print(f"[{label}] {i}/{n} {time.time() - t0:.0f}s", flush=True)
    return out
