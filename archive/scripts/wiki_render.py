r"""Adapt docs/THEORY_NOTES.md for GitHub's markdown renderer (wiki + blob).

GitHub runs its markdown emphasis pass over math spans before MathJax sees them,
so `_` and `*` inside a span can be eaten as italics. For example

    $c_k^*, r^*$          ->  <em>...</em>, span left as literal text
    $(B_\tau)_t = \tau(a_k + \xi_{1,\mathrm{key}})$   ->  same

Replacing `_` and `*` with the HTML entities &#95; and &#42; keeps them away
from the emphasis parser; the entities decode back to `_` and `*` before the
span is handed to MathJax, so the rendered output is unchanged.

Usage: python3 scripts/wiki_render.py docs/THEORY_NOTES.md > out.md
"""
import re
import sys

SPAN = re.compile(r"(?<!\\)\$(?!\$)([^$\n]+?)\$(?!\$)")
DISPLAY_LINE = re.compile(r"^(\s*)\$\$(.+)\$\$\s*$")
GOOD_PREV = set(" (")
BAD_LINT: list[str] = []


def body(s: str) -> str:
    return s.replace("_", "&#95;").replace("*", "&#42;")


def escape(m: re.Match) -> str:
    return "$" + body(m.group(1)) + "$"


def convert(text: str) -> str:
    out = []
    for line in text.split("\n"):
        dm = DISPLAY_LINE.match(line)
        if dm:  # one-line $$...$$ block: escape its contents too
            out.append(f"{dm.group(1)}$${body(dm.group(2))}$$")
            continue
        for m in SPAN.finditer(line):
            prev = line[m.start() - 1] if m.start() else " "
            if prev not in GOOD_PREV:
                BAD_LINT.append(f"opening $ after {prev!r}: {m.group(0)[:60]}")
        out.append(SPAN.sub(escape, line))
    return "\n".join(out)


if __name__ == "__main__":
    src = open(sys.argv[1], encoding="utf-8").read()
    sys.stdout.write(convert(src))
    for msg in BAD_LINT:
        print(f"wiki_render: {msg}", file=sys.stderr)
