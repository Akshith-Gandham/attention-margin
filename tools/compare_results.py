import argparse
import json
import math
import sys

ap = argparse.ArgumentParser()
ap.add_argument("new")
ap.add_argument("old")
ap.add_argument("--tol", type=float, default=1e-9)
ap.add_argument("--prefix", action="store_true")
ap.add_argument("--keys", nargs="*", default=[])
args = ap.parse_args()


def walk(a, b, path, bad):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            bad.append((path, "type"))
            return
        for k in a:
            if k not in b:
                bad.append((path + "/" + k, "missing in old"))
            else:
                walk(a[k], b[k], path + "/" + k, bad)
    elif isinstance(a, list):
        if not isinstance(b, list):
            bad.append((path, "type"))
            return
        if len(a) != len(b):
            if not (args.prefix and len(a) < len(b)):
                bad.append((path, f"length {len(a)} vs {len(b)}"))
                return
            b = b[: len(a)]
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", bad)
    elif isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if math.isnan(a) and math.isnan(b):
                return
            if abs(a - b) > args.tol * max(1.0, abs(b)):
                bad.append((path, f"{a} vs {b}"))
        else:
            bad.append((path, f"{a} vs {b}"))
    elif a != b:
        bad.append((path, f"{a} vs {b}"))


new = json.load(open(args.new))["metrics"]
old = json.load(open(args.old))["metrics"]
if args.keys:
    new = {k: new[k] for k in args.keys}
bad: list[tuple[str, str]] = []
walk(new, old, "", bad)
print(f"{args.new} vs {args.old}: {'IDENTICAL' if not bad else str(len(bad)) + ' DIFFERENCES'}")
for p, m in bad[:10]:
    print("  ", p, m)
sys.exit(1 if bad else 0)
