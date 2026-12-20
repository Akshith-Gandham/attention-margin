import argparse
import csv
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--claims", default="CLAIMS.csv")
ap.add_argument("--strict", action="store_true")
args = ap.parse_args()


def lookup(path, spec):
    with open(path) as f:
        d = json.load(f)
    cur = d["metrics"]
    for k in (spec.split("/") if "/" in spec else spec.split(".")):
        cur = cur[int(k)] if isinstance(cur, list) else cur[k]
    return float(cur), d.get("manifest")


bad = 0
with open(args.claims, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    try:
        actual, man = lookup(r["result_file"], r["json_path"])
        tol = float(r["tol"])
        ok = abs(actual - float(r["expected_value"])) <= tol
        why = f"actual={actual:.6g} expected={r['expected_value']} tol={tol:g}"
        if ok and man is None:
            ok, why = False, "result file has no manifest"
        if ok and args.strict:
            if man["dirty"]:
                ok, why = False, "result produced from a dirty tree"
            elif r["git_sha"] and man["git_sha"] != r["git_sha"]:
                ok, why = False, f"git sha {man['git_sha']} != {r['git_sha']}"
        if ok and r.get("stochastic", "") == "1" and not (r.get("ci_low") and r.get("ci_high")):
            ok, why = False, "stochastic claim without ci_low/ci_high"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {e}"
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {r['claim_id']:28s} {why}")
print(f"{len(rows) - bad}/{len(rows)} claims verified")
sys.exit(1 if bad else 0)
