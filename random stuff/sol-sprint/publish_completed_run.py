"""Publish a terminal Sol run without transferring GitHub credentials to Sol."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile

REPO = "https://github.com/Akshith-Gandham/attention-margin.git"
TERMINAL = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
            "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}

REMOTE = r"""
set -euo pipefail
cd "$1"
bootstrap="$2"
dispatcher=$(cat logs/stage4-launch-id.txt)
ids=$(awk '{print $2}' logs/submitted-jobs.txt)
if [[ -f stage4-submission/jobs.txt ]]; then
    ids+=$'\n'$(awk '$1 != "device" {print $2}' stage4-submission/jobs.txt)
fi
ids=$(printf '%s\n' "$bootstrap" "$dispatcher" "$ids" | sed '/^$/d' | paste -sd, -)
sacct -X -n -P -j "$ids" --format=JobID%48,JobName%40,State,ExitCode,Elapsed
printf 'EXPECTED=%s\nDISPATCHER=%s\n' "$ids" "$dispatcher"
"""


def remote(root, bootstrap, script):
    command = f"bash -s -- {shlex.quote(root)} {bootstrap}"
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "sol", command],
                          input=script.encode(), stdout=subprocess.PIPE, check=True, timeout=120).stdout


def status(root, bootstrap):
    text = remote(root, bootstrap, REMOTE).decode()
    metadata = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    expected = set(metadata["EXPECTED"].split(","))
    jobs = [dict(zip(("id", "name", "state", "exit_code", "elapsed"), line.split("|")))
            for line in text.splitlines() if "|" in line]
    seen = {job["id"].split("_")[0] for job in jobs}
    if not expected.issubset(seen) or any(job["state"].split()[0] not in TERMINAL for job in jobs):
        return None
    # The dispatcher can add jobs during the first status snapshot. Confirm the IDs and state together.
    if remote(root, bootstrap, REMOTE).decode() != text:
        return None
    return jobs


EXPORT = r"""
set -euo pipefail
cd "$1"
shopt -s nullglob
files=(logs/submitted-jobs.txt logs/stage4-launch-id.txt)
if [[ -f stage4-submission/jobs.txt ]]; then files+=(stage4-submission/jobs.txt); fi
for name in sol-smoke score-select score-test score-diagnostic; do
    if [[ -f runs/$name.json ]]; then files+=("runs/$name.json"); fi
done
files+=(runs/synthetic/task-*.json runs/select/E[012]-*.json)
files+=(runs/stage4/*.dev.json runs/stage4/*.test.json runs/stage4/*.diagnostic.json)
tar -czf - -- "${files[@]}"
"""


def copy_artifacts(archive, dest):
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            name = member.name
            allowed = re.fullmatch(
                r"(?:logs/(?:submitted-jobs|stage4-launch-id)\.txt|stage4-submission/jobs\.txt|"
                r"runs/(?:sol-smoke|score-select|score-test|score-diagnostic)\.json|"
                r"runs/(?:synthetic/task-\d+|select/E[012]-(?:sst2|fpb|tfn)|"
                r"stage4/E[12]-(?:sst2|tfn)-k(?:0|64)-(?:M1|M2|SA2|broadcast)\."
                r"(?:dev|test|diagnostic))\.json)", name)
            if not allowed or not member.isfile() or member.size > 50_000_000:
                raise ValueError(f"Unexpected archive entry: {name}")
            body = tar.extractfile(member).read()
            if name.endswith(".json"):
                json.loads(body)
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)


def git(cwd, *args, capture=False):
    return subprocess.run(
        ["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
         "-c", "user.name=Attention Margin Sol Publisher",
         "-c", "user.email=attention-margin-sol@users.noreply.github.com", *args],
        cwd=cwd, check=True, stdout=subprocess.PIPE if capture else None,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol-root", required=True)
    ap.add_argument("--bootstrap", type=int, required=True)
    ap.add_argument("--state", type=Path, required=True)
    args = ap.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    marker = args.state / f"{args.bootstrap}.published"
    if marker.exists():
        return
    jobs = status(args.sol_root, args.bootstrap)
    if jobs is None:
        print("Sol still has unfinished or unaccounted jobs", flush=True)
        return
    archive = remote(args.sol_root, args.bootstrap, EXPORT)
    with tempfile.TemporaryDirectory(prefix="attn-sol-publish-") as tmp:
        work = Path(tmp) / "repo"
        git(tmp, "clone", "--quiet", "--depth=1", "--branch", "main", REPO, str(work))
        folder = work / "random stuff" / "sol-sprint" / f"sol-{args.bootstrap}"
        copy_artifacts(archive, folder)
        (folder / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
        failed = [job for job in jobs if job["state"] != "COMPLETED"]
        summary = "# Sol run results\n\n"
        summary += f"{len(jobs)-len(failed)} jobs or array tasks completed; {len(failed)} did not complete successfully.\n\n"
        summary += "See [job states](jobs.json) and the [available results](runs/).\n"
        if failed:
            summary += "\n| Job | State | Exit code |\n| --- | --- | --- |\n"
            summary += "".join(f"| {j['id']} {j['name']} | {j['state']} | {j['exit_code']} |\n" for j in failed)
        (folder / "README.md").write_text(summary)
        git(work, "add", "--", str(folder.relative_to(work)))
        if git(work, "diff", "--cached", "--name-only", capture=True).stdout.strip():
            git(work, "commit", "--quiet", "-m", f"Publish Sol sprint {args.bootstrap} results")
            git(work, "push", "origin", "HEAD:main")
        published = git(work, "rev-parse", "HEAD", capture=True).stdout
    marker.write_bytes(published)
    print(f"Published Sol sprint {args.bootstrap}: {published.decode().strip()}", flush=True)


if __name__ == "__main__":
    main()
