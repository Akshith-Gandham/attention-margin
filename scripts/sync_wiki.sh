#!/usr/bin/env bash
# Mirror docs/THEORY_NOTES.md into the repository wiki, so the notes have their
# own tab in the GitHub repo nav instead of living in the README body.
#
# Edit docs/THEORY_NOTES.md, never the wiki page: this script overwrites it.
set -euo pipefail

SLUG="${WIKI_SLUG:-Akshith-Gandham/attention-margin}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="docs/THEORY_NOTES.md"
PAGE="Theory-Notes.md"
REMOTE="https://github.com/${SLUG}.wiki.git"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if [ ! -f "$ROOT/$SRC" ]; then
  echo "missing $SRC" >&2
  exit 1
fi

if ! git clone -q "$REMOTE" "$WORK/wiki" 2>/dev/null; then
  cat >&2 <<EOF
The wiki repository does not exist yet (GitHub creates it with the first page).

  1. open https://github.com/${SLUG}/wiki
  2. click "Create the first page" and save anything
  3. re-run: make wiki

EOF
  exit 1
fi

cd "$WORK/wiki"
{
  printf '> Mirrored from [`%s`](https://github.com/%s/blob/main/%s) by `make wiki`.\n' \
    "$SRC" "$SLUG" "$SRC"
  printf '> Edit that file (and `HYPOTHESES.md`), not this page.\n\n'
  python3 "$ROOT/scripts/wiki_render.py" "$ROOT/$SRC"
} > "$PAGE"

if [ ! -f Home.md ] || ! grep -q 'Theory-Notes' Home.md; then
  {
    printf '# %s wiki\n\n' "${SLUG##*/}"
    printf -- '- **[Theory Notes](Theory-Notes)** — derivations, proofs and proof status for every claim\n'
  } > Home.md
fi

git add -A
if git diff --cached --quiet; then
  echo "wiki already up to date: https://github.com/${SLUG}/wiki/Theory-Notes"
  exit 0
fi

git -c user.name="${GIT_AUTHOR_NAME:-wiki-sync}" \
    -c user.email="${GIT_AUTHOR_EMAIL:-wiki-sync@localhost}" \
    commit -q -m "Sync Theory Notes from ${SRC}"
git push -q origin HEAD
echo "pushed: https://github.com/${SLUG}/wiki/Theory-Notes"
