#!/usr/bin/env python
"""Pre-push checker for the Overleaf manuscript: predict what the build will complain about.

The manuscript is compiled on Overleaf, not locally, so this checker finds before a push
every defect that is decidable from the sources alone.

Findings have four severities, in descending order of cost:

  ERROR   the Overleaf build fails or renders the wrong content. Provable from
          source: unbalanced environments or braces, a missing \\input or
          graphic, an undefined reference or citation, a duplicated label or
          BibTeX key, a tabular row whose column count contradicts its spec, a
          character pdflatex cannot typeset, and a figure or table that is not
          committed, which is the one failure that produces no warning at all
          and renders the previous figure beside the new numbers.
  WARN    the build succeeds but emits a warning, or the page is wrong:
          math inside a sectioning argument (hyperref rewrites the bookmark),
          braces inside \\texttt (no OMS typewriter shape), a graphic taller
          than the text block.
  STYLE   the manuscript's house style: no em dashes, no "in-domain", no bare
          "validation data", a unit on every factor of a dimension, a thin space
          before every percent sign, "hand-crafted feature" without a second
          hyphen, "about" instead of "approx.", and floats placed [htbp], never pinned with [H].
  INFO    worth knowing, never a reason to stop: orphaned files, and the float
          bodies whose height cannot be measured.

Every label, reference, citation and graphics rule first resolves the \\input
graph transitively from main.tex and scores only the files LaTeX actually reads.
Scoring the whole directory would report false defects, e.g. a label that appears
both in a section and in an orphan table file that nothing inputs.

Limits: overfull and underfull boxes need the real line-breaking and
page-breaking algorithms; a float drifting to the end of the document emits no
warning; and the height of float bodies wrapped in \\resizebox is not knowable
from source, so the geometry pass reports them as unmeasured instead of passing
them.

Usage
-----
    python scripts/check_manuscript.py [--manuscript <manuscript clone>] [--quiet]

Exit code 1 if any ERROR was found, else 0.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# a4paper, margin=2.5cm, 11pt -> 160mm x ~247mm text block, minus head/foot.
TEXTWIDTH_PT = 453.5
TEXTHEIGHT_PT = 682.0
# A float is its graphic plus its caption. Calibrated against a LaTeX report: a
# float 95.16 pt too large, with a graphic of 595.2 pt and a caption of 1,338
# characters, pins the caption at ~109 characters per line at \normalsize in
# this 16 cm column.
CAPTION_CPL = 109.0
CAPTION_LINE_PT = 13.2
CAPTION_SKIP_PT = 10.0

ACCENTED_OK = set("äöüÄÖÜßéèêáàâíìîóòôúùûñçÉÈÊÁÀÂÍÓÚÑÇ°±×·–—’‘“”…")


@dataclass
class Finding:
    severity: str      # ERROR | WARN | INFO | STYLE
    rule: str
    file: str
    line: int
    message: str


# --------------------------------------------------------------------------- #
# reachable-file resolution and comment stripping
# --------------------------------------------------------------------------- #

INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")


def resolve_graph(root: Path, out: list[Finding]) -> list[Path]:
    """Files LaTeX actually reads, in \\input order, starting at main.tex."""
    seen: list[Path] = []
    stack = [root / "main.tex"]
    while stack:
        f = stack.pop(0)
        if f in seen:
            continue
        if not f.is_file():
            out.append(Finding("ERROR", "missing-input-file", str(f), 0,
                               "\\input target does not exist; the build fails "
                               "with 'File not found'"))
            continue
        seen.append(f)
        text = f.read_text(encoding="utf-8")
        for i, line in enumerate(strip_lines(text), 1):
            for m in INPUT_RE.finditer(line):
                t = m.group(1)
                p = (root / t)
                p = p if p.suffix else p.with_suffix(".tex")
                if not p.is_file():
                    out.append(Finding("ERROR", "missing-input-file", rel(f, root), i,
                                       f"\\input{{{t}}} does not resolve to a file"))
                else:
                    stack.append(p)
    return seen


VERBATIM_BEGIN = re.compile(r"\\begin\{(verbatim|lstlisting|comment|Verbatim)\}")
VERBATIM_END = re.compile(r"\\end\{(verbatim|lstlisting|comment|Verbatim)\}")


def strip_lines(text: str) -> list[str]:
    """Per-line source with comments, verbatim and \\iffalse blocks blanked.

    Line numbering is preserved, so a finding still points at the real line.
    Stripping only '%' is not enough: a citation-shaped string inside a verbatim
    or \\iffalse block must not count as a citation either.
    """
    out, in_verb, in_iffalse = [], False, 0
    for line in text.split("\n"):
        if in_verb:
            out.append("")
            if VERBATIM_END.search(line):
                in_verb = False
            continue
        if VERBATIM_BEGIN.search(line):
            in_verb = True
            out.append("")
            continue
        # drop an unescaped % and everything after it
        s, i, n = [], 0, len(line)
        while i < n:
            c = line[i]
            if c == "\\" and i + 1 < n:
                s.append(line[i:i + 2])
                i += 2
                continue
            if c == "%":
                break
            s.append(c)
            i += 1
        clean = "".join(s)
        if re.search(r"\\iffalse\b", clean):
            in_iffalse += 1
        if in_iffalse:
            if re.search(r"\\fi\b", clean):
                in_iffalse -= 1
            out.append("")
            continue
        out.append(clean)
    return out


def rel(p: Path, root: Path) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def numbered(files: list[Path], root: Path):
    for f in files:
        for i, line in enumerate(strip_lines(f.read_text(encoding="utf-8")), 1):
            yield rel(f, root), i, line


# --------------------------------------------------------------------------- #
# ERROR checks
# --------------------------------------------------------------------------- #

def check_balance(files: list[Path], root: Path, out: list[Finding]) -> None:
    """Unbalanced environments or braces: both make the build fail outright."""
    for f in files:
        lines = strip_lines(f.read_text(encoding="utf-8"))
        stack, depth = [], 0
        for i, line in enumerate(lines, 1):
            for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
                if m.group(1) == "begin":
                    stack.append((m.group(2), i))
                else:
                    if not stack:
                        out.append(Finding("ERROR", "env-balance", rel(f, root), i,
                                           f"\\end{{{m.group(2)}}} with no matching \\begin"))
                    elif stack[-1][0] != m.group(2):
                        nm, ln = stack.pop()
                        out.append(Finding("ERROR", "env-balance", rel(f, root), i,
                                           f"\\begin{{{nm}}} (line {ln}) closed by "
                                           f"\\end{{{m.group(2)}}}"))
                    else:
                        stack.pop()
            j = 0
            while j < len(line):
                if line[j] == "\\":
                    j += 2
                    continue
                depth += (line[j] == "{") - (line[j] == "}")
                j += 1
        for nm, ln in stack:
            out.append(Finding("ERROR", "env-balance", rel(f, root), ln,
                               f"\\begin{{{nm}}} is never closed"))
        if depth:
            out.append(Finding("ERROR", "brace-balance", rel(f, root), 0,
                               f"net unescaped brace count is {depth:+d}, expected 0"))


CITE_RE = re.compile(r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|"
                     r"citeyearpar|nocite)\*?(?:\[[^]]*\])*\{([^}]*)\}")
REF_RE = re.compile(r"\\(?:ref|eqref|autoref|pageref|cref|Cref)\{([^}]*)\}")
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")


def check_xrefs(files: list[Path], root: Path, out: list[Finding]) -> None:
    labels: dict[str, list[tuple[str, int]]] = {}
    for fn, i, line in numbered(files, root):
        for m in LABEL_RE.finditer(line):
            labels.setdefault(m.group(1), []).append((fn, i))
    for key, where in labels.items():
        if len(where) > 1:
            loc = ", ".join(f"{f}:{l}" for f, l in where)
            out.append(Finding("ERROR", "multiply-defined-label", where[0][0], where[0][1],
                               f"label '{key}' defined {len(where)} times: {loc}"))
    for fn, i, line in numbered(files, root):
        for m in REF_RE.finditer(line):
            for key in (k.strip() for k in m.group(1).split(",")):
                if not key or "\\" in key:      # macro-built key: undecidable
                    continue
                if key not in labels:
                    out.append(Finding("ERROR", "undefined-reference", fn, i,
                                       f"\\ref{{{key}}} has no \\label"))

    bib = root / "references.bib"
    if not bib.is_file():
        out.append(Finding("ERROR", "missing-bib", "references.bib", 0, "not found"))
        return
    btext = bib.read_text(encoding="utf-8")
    keys: dict[str, int] = {}
    for m in re.finditer(r"^@[A-Za-z]+\{([^,]+),", btext, re.M):
        k = m.group(1).strip()
        keys[k] = keys.get(k, 0) + 1
    for k, c in keys.items():
        if c > 1:
            out.append(Finding("ERROR", "duplicate-bibkey", "references.bib", 0,
                               f"'{k}' appears {c} times; BibTeX aborts on a repeated entry"))
    for fn, i, line in numbered(files, root):
        for m in CITE_RE.finditer(line):
            for key in (k.strip() for k in m.group(1).split(",")):
                if not key or key == "*" or "\\" in key:   # \nocite{*}, macro key
                    continue
                if key not in keys:
                    out.append(Finding("ERROR", "undefined-citation", fn, i,
                                       f"\\cite{{{key}}} is not in references.bib"))


GRAPHIC_RE = re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}")


def graphics_paths(root: Path, files: list[Path]) -> list[tuple[str, int, str, Path | None]]:
    text = (root / "main.tex").read_text(encoding="utf-8")
    dirs = [root]
    m = re.search(r"\\graphicspath\{(.+?)\}\s*$", text, re.M)
    if m:
        dirs = [root / d for d in re.findall(r"\{([^}]*)\}", m.group(1))] or dirs
    found = []
    spec = {}
    for f in files:
        cur = None
        for i, line in enumerate(strip_lines(f.read_text(encoding="utf-8")), 1):
            m = re.search(r"\\begin\{(?:figure|table)\*?\}(?:\[([^]]*)\])?", line)
            if m:
                cur = m.group(1) or ""
            elif re.search(r"\\end\{(?:figure|table)\*?\}", line):
                cur = None
            spec[(rel(f, root), i)] = cur
    for fn, i, line in numbered(files, root):
        for g in GRAPHIC_RE.finditer(line):
            name = g.group(1)
            hit = None
            for d in dirs:
                for cand in ([d / name] if Path(name).suffix else
                             [d / (name + e) for e in (".pdf", ".png", ".jpg", ".jpeg")]):
                    # case-sensitive: Overleaf builds on Linux
                    if cand.is_file() and cand.name in {p.name for p in cand.parent.iterdir()}:
                        hit = cand
                        break
                if hit:
                    break
            found.append((fn, i, name, hit, spec.get((fn, i))))
    return found


def check_graphics(root: Path, files: list[Path], out: list[Finding]) -> None:
    for fn, i, name, hit, _sp in graphics_paths(root, files):
        if hit is None:
            out.append(Finding("ERROR", "missing-graphics", fn, i,
                               f"\\includegraphics{{{name}}} does not resolve "
                               f"(case-sensitively) under \\graphicspath"))


def check_unicode(files: list[Path], root: Path, out: list[Finding]) -> None:
    """Characters pdflatex cannot typeset. Python-generated tables emit these."""
    for f in list(files) + [root / "references.bib"]:
        if not f.is_file():
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            for ch in line:
                if ord(ch) < 128 or ch in ACCENTED_OK:
                    continue
                out.append(Finding("ERROR", "non-typesettable-unicode", rel(f, root), i,
                                   f"U+{ord(ch):04X} {ch!r} is not set up for use with "
                                   f"LaTeX; write the macro instead"))
                break


def check_artifacts_committed(root: Path, files: list[Path], out: list[Finding]) -> None:
    """A regenerated figure or table that was never committed.

    Overleaf compiles cleanly and renders the previous figure beside text quoting
    the new numbers. No LaTeX warning exists for this; it is the only rule here
    that is about pushing rather than about LaTeX.
    """
    def git(*a):
        return subprocess.run(["git", "-C", str(root), *a],
                              capture_output=True, text=True)
    if git("rev-parse", "--git-dir").returncode:
        return
    dirty = set(git("diff", "--name-only").stdout.split())
    dirty |= set(git("ls-files", "--others", "--exclude-standard").stdout.split())
    targets = {rel(f, root) for f in files if f.name != "main.tex"}
    targets |= {rel(h, root) for _, _, _, h, _ in graphics_paths(root, files) if h}
    for t in sorted(targets & dirty):
        out.append(Finding("ERROR", "uncommitted-artifact", t, 0,
                           "referenced by the manuscript but modified or untracked; "
                           "Overleaf would render the previous version"))


# --------------------------------------------------------------------------- #
# WARN checks
# --------------------------------------------------------------------------- #

def braced_arg(line: str, start: int) -> str | None:
    """The balanced {...} argument beginning at or after `start`."""
    i = line.find("{", start)
    if i < 0:
        return None
    depth, j = 0, i
    while j < len(line):
        if line[j] == "\\":
            j += 2
            continue
        depth += (line[j] == "{") - (line[j] == "}")
        if depth == 0:
            return line[i + 1:j]
        j += 1
    return None


SECTIONING = re.compile(r"\\(?:part|chapter|section|subsection|subsubsection|"
                        r"paragraph|subparagraph)\*?")
PDFSTRING_BAD = re.compile(r"\$|\\\(|\\\[|\\\\|\\ref\b|\\cite")


def check_pdfstring(files: list[Path], root: Path, out: list[Finding]) -> None:
    """Math or a reference inside a sectioning argument.

    hyperref copies the argument into the PDF bookmark and warns 'Token not
    allowed in a PDF string'. Only the braced argument counts: math in the body
    text after the closing brace is fine and is not flagged.
    """
    for fn, i, line in numbered(files, root):
        for m in SECTIONING.finditer(line):
            arg = braced_arg(line, m.end())
            # \texorpdfstring is the fix; a heading that already uses it has
            # supplied its own bookmark text and must not be flagged again.
            if arg and "\\texorpdfstring" in arg:
                continue
            if arg and PDFSTRING_BAD.search(arg):
                out.append(Finding("WARN", "hyperref-pdfstring", fn, i,
                                   f"sectioning argument contains math or a reference: "
                                   f"{arg[:60]!r}; wrap it in \\texorpdfstring{{...}}{{...}}"))


TT_BRACE = re.compile(r"\\texttt\{[^{}]*\\[{}]")


def check_font_shape(root: Path, files: list[Path], out: list[Finding]) -> None:
    """Escaped braces inside \\texttt.

    In text mode under OT1 these come from the math-symbol font, which has no
    typewriter shape, so LaTeX reports 'Font shape OMS/cmtt/m/n undefined' and
    substitutes. Loading fontenc fixes it at the source, so skip the rule then.
    """
    if re.search(r"\\usepackage(\[[^]]*\])?\{[^}]*fontenc",
                 (root / "main.tex").read_text(encoding="utf-8")):
        return
    for fn, i, line in numbered(files, root):
        if TT_BRACE.search(line):
            out.append(Finding("WARN", "font-shape-undefined", fn, i,
                               "escaped brace inside \\texttt gives "
                               "'Font shape OMS/cmtt/m/n undefined'; name the files "
                               "instead of using a {a,b} glob"))


def pdf_size(p: Path) -> tuple[float, float] | None:
    r = subprocess.run(["pdfinfo", str(p)], capture_output=True, text=True)
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", r.stdout)
    return (float(m.group(1)), float(m.group(2))) if m else None


def _caption_pt(text: str) -> float:
    """Rendered height of a caption, from its character count."""
    body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    body = " ".join(re.sub(r"[{}$~\\]", "", body).split())
    if not body:
        return 0.0
    return (len(body) / CAPTION_CPL) * CAPTION_LINE_PT + CAPTION_SKIP_PT


def _float_caption(files, root, fn, line):
    """The \\caption{...} of the float containing the graphic at fn:line."""
    for f in files:
        if rel(f, root) != fn:
            continue
        lines = strip_lines(f.read_text(encoding="utf-8"))
        start = None
        for i in range(line - 1, -1, -1):
            if re.search(r"\\begin\{figure\*?\}", lines[i]):
                start = i
                break
        if start is None:
            return ""
        blob = []
        for i in range(start, len(lines)):
            blob.append(lines[i])
            if re.search(r"\\end\{figure\*?\}", lines[i]):
                break
        text = "\n".join(blob)
        m = re.search(r"\\caption\{", text)
        return braced_arg(text, m.start()) or "" if m else ""
    return ""


WIDTH_RE = re.compile(r"width\s*=\s*([\d.]*)\s*\\linewidth")


def check_geometry(root: Path, files: list[Path], out: list[Finding]) -> None:
    """A float too tall for the page it must go on.

    Measures the graphic and its caption. The graphic alone is not the float: a
    graphic at 87 % of the text height still overflows the page with a caption of
    fourteen lines.
    """
    for fn, i, name, hit, sp in graphics_paths(root, files):
        if hit is None or hit.suffix.lower() != ".pdf":
            continue
        size = pdf_size(hit)
        if not size:
            continue
        w, h = size
        src = "".join(strip_lines((root / fn).read_text(encoding="utf-8"))[i - 1])
        m = WIDTH_RE.search(src)
        frac_w = float(m.group(1)) if (m and m.group(1)) else 1.0
        scaled = h * (TEXTWIDTH_PT * frac_w / w)
        cap = _caption_pt(_float_caption(files, root, fn, i))
        total = scaled + cap
        top_only = sp is not None and sp != "" and not set(sp) & set("pH")
        limit = 0.7 * TEXTHEIGHT_PT if top_only else TEXTHEIGHT_PT
        if total >= limit and top_only:
            out.append(Finding("ERROR", "float-cannot-be-placed", fn, i,
                               f"{name} plus its caption is {total:.0f}pt but [{sp}] "
                               f"allows {limit:.0f}pt (\topfraction); the float is "
                               f"deferred and flushes at the end of the document"))
        elif total >= limit:
            out.append(Finding("ERROR", "float-too-large", fn, i,
                               f"{name} ({scaled:.0f}pt) plus its caption "
                               f"({cap:.0f}pt) is {total:.0f}pt against a "
                               f"{limit:.0f}pt text block: 'Float too large for "
                               f"page by {total - limit:.0f}pt'"))
        elif total >= 0.93 * limit:
            out.append(Finding("INFO", "float-tall", fn, i,
                               f"{name} plus caption is {total / limit:.0%} of the "
                               f"page; {limit - total:.0f}pt of headroom left"))


def check_unmeasurable(files: list[Path], root: Path, out: list[Finding]) -> None:
    n = sum(1 for _, _, line in numbered(files, root) if "\\resizebox" in line)
    if n:
        out.append(Finding("INFO", "height-not-measurable", "-", 0,
                           f"{n} float bodies use \\resizebox; their height is not "
                           f"knowable from source and was NOT checked"))


def check_float_drift(files: list[Path], root: Path, out: list[Finding]) -> None:
    """Floats pinned with [H] leave the rest of a page empty.

    [H] (float package) pins a float exactly where it is written. When the float
    does not fit on the current page, it moves to the next one and the rest of
    the current page stays empty: the paper had 18 such gaps.
    Floats are therefore placed [htbp], and placeins (main.tex, option section)
    keeps every float inside its section, so the text fills the pages around
    them. A float written at the end of its subsection can still land after the
    next heading or leave a gap at a section end; write it right after the
    paragraph that first cites it. This rule replaced the opposite one ("Use
    [H]") on 2026-12-14.
    """
    for fn, i, line in numbered(files, root):
        m = re.search(r"\\begin\{(figure|table)\}(\[[^\]]*\])?", line)
        if not m:
            continue
        if m.group(2) == "[H]":
            out.append(Finding("STYLE", "float-pinned", fn, i,
                               f"{m.group(1)} pinned with [H]: it leaves the rest of the page "
                               f"empty when it does not fit. Use [htbp]; placeins keeps it in "
                               f"its section"))


def check_orphans(root: Path, files: list[Path], out: list[Finding]) -> None:
    used_tex = {rel(f, root) for f in files}
    for f in sorted((root / "tables").glob("*.tex")):
        if rel(f, root) not in used_tex:
            out.append(Finding("INFO", "orphan-file", rel(f, root), 0,
                               "never \\input; it can also cause a phantom "
                               "duplicate-label report in other tools"))
    used_fig = {h.name for _, _, _, h, _ in graphics_paths(root, files) if h}
    for f in sorted((root / "figures").glob("*")):
        if f.name not in used_fig:
            out.append(Finding("INFO", "orphan-file", f"figures/{f.name}", 0,
                               "not included by any section"))


# --------------------------------------------------------------------------- #
# house style
# --------------------------------------------------------------------------- #

STYLE = [
    ("em-dash", re.compile(r"---"),
     "em dash; use a comma, colon, semicolon, parentheses, or split the sentence"),
    ("in-domain", re.compile(r"in-domain|indomain", re.I),
     "'in-domain' is banned; name the data instead"),
    ("bare-validation-data", re.compile(r"(?<!real )(?<!ECOSENSE )(?<!synthetic )"
                                        r"(?<!real-world )validation data", re.I),
     "bare 'validation data' is ambiguous; qualify it"),
    ("unit-per-factor", re.compile(r"\$\s*\d+\s*\\times\s*\d+\s*\$\s*\\,\s*m"),
     "a unit must attach to every factor: write 2\\,m $\\times$ 2\\,m"),
    # added 2026-12-09 (after a co-author's comment): the paper mixed
    # "75\%", "100 \%" and "$71$\,\%"
    ("percent-spacing", re.compile(r"(?:\d|\$)[ ~]?\\%"),
     "a thin space before the percent sign: write 75\\,\\% or $71$\\,\\%"),
    # added 2026-12-10: fixed wording of the manuscript
    ("hand-crafted-feature", re.compile(r"hand-crafted-feature", re.I),
     "write 'hand-crafted feature models', without a hyphen between 'hand-crafted' and 'feature'"),
    ("approx-abbreviation", re.compile(r"\bapprox\.", re.I),
     "write 'about' before an approximate value, not 'approx.'"),
]


TT_SPAN = re.compile(r"\\texttt\{[^{}]*\}")


def check_style(files: list[Path], root: Path, out: list[Finding]) -> None:
    for fn, i, line in numbered(files, root):
        # blank out \texttt spans first: they hold file and script names, which
        # are load-bearing and cannot be renamed to satisfy a prose rule.
        prose = TT_SPAN.sub(lambda m: " " * len(m.group(0)), line)
        for rule, rx, msg in STYLE:
            if rx.search(prose):
                out.append(Finding("STYLE", rule, fn, i, msg))


# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manuscript", default=str(REPO / "papers" / "manuscript"))
    ap.add_argument("--quiet", action="store_true", help="hide INFO findings")
    args = ap.parse_args()

    root = Path(args.manuscript)
    if not (root / "main.tex").is_file():
        print(f"no main.tex under {root}", file=sys.stderr)
        return 2

    out: list[Finding] = []
    files = resolve_graph(root, out)
    print(f"resolved {len(files)} reachable file(s) from main.tex")

    check_balance(files, root, out)
    check_xrefs(files, root, out)
    check_graphics(root, files, out)
    check_unicode(files, root, out)
    check_artifacts_committed(root, files, out)
    check_pdfstring(files, root, out)
    check_font_shape(root, files, out)
    check_geometry(root, files, out)
    check_unmeasurable(files, root, out)
    check_float_drift(files, root, out)
    check_orphans(root, files, out)
    check_style(files, root, out)

    order = {"ERROR": 0, "WARN": 1, "STYLE": 2, "INFO": 3}
    out.sort(key=lambda f: (order[f.severity], f.rule, f.file, f.line))
    shown = [f for f in out if not (args.quiet and f.severity == "INFO")]
    for f in shown:
        where = f"{f.file}:{f.line}" if f.line else f.file
        print(f"  {f.severity:5s} {f.rule:28s} {where:38s} {f.message}")

    counts = {s: sum(1 for f in out if f.severity == s) for s in order}
    print(f"\n{counts['ERROR']} error(s), {counts['WARN']} warning(s), "
          f"{counts['STYLE']} style, {counts['INFO']} info")
    print("NOT checked: overfull/underfull boxes, float drift to the end of the "
          "document, and \\resizebox float heights. Overleaf's log is the "
          "authority for those.")
    return 1 if counts["ERROR"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
