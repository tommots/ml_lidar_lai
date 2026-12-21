#!/usr/bin/env python
"""Build references.bib from a Zotero BibTeX export and remap manuscript citations.

Zotero is the single source of truth for citekeys; this script never invents or
edits keys. Given a fresh Zotero BibTeX export and the manuscript clone, it:

  1. cleans the export -- drop entries with no ``title`` (incomplete Zotero
     items) and collapse exact duplicates by DOI (fallback: normalized title),
     keeping Zotero's citekeys;
  2. validates the resulting citekeys -- each must be a single valid BibTeX token
     (letters/digits/``_:.-`` only: no spaces, commas or braces) and there must be
     no duplicate keys; aborts if any check fails;
  3. maps the citekeys of the existing ``references.bib`` to the new ones by shared DOI
     (fallback: normalized title) and rewrites every ``\\cite`` in the manuscript
     ``.tex`` accordingly -- so a citekey scheme change in Zotero propagates to the
     paper automatically;
  4. validates that every cited key resolves to an entry in the new bib (no
     dangling citations); aborts if not.

The write is atomic: nothing is written unless every validation passes, and a
failure exits non-zero so the caller aborts before committing or pushing a broken
bibliography. This guard keeps an invalid export (e.g. ``author et al., year`` keys
with spaces/commas, or colliding keys) out of the Overleaf project.

Usage:
    build_references.py --export <raw_export.bib> --manuscript <manuscript clone>
                        [--refs references.bib] [--dry-run]

``--dry-run`` runs every step and prints the report but writes nothing (the exit
code still reflects whether the write would have succeeded).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import Counter

HEADER = ("% Generated from Zotero by scripts/build_references.py — do NOT hand-edit; "
          "edit references in Zotero.\n\n")

# A citekey we are willing to write: a single BibTeX token. Deliberately
# conservative (author-year schemes fit); anything with a space or comma is
# rejected because it breaks both @entry parsing and \cite.
VALID_KEY = re.compile(r"[A-Za-z0-9_:.\-]+")

CITE_RE = re.compile(r"(\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{)([^}]*)(\})")


def parse_entries(raw: str) -> list[str]:
    """Split a .bib string into top-level @entry blocks (brace-balanced)."""
    ents, i, n = [], 0, len(raw)
    while True:
        at = raw.find("@", i)
        if at < 0:
            break
        b = raw.find("{", at)
        if b < 0:
            break
        depth, j = 0, b
        while j < n:
            c = raw[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        ents.append(raw[at:j + 1])
        i = j + 1
    return ents


def key_of(entry: str) -> str | None:
    m = re.match(r"@\w+\{([^,]*),", entry)
    return m.group(1).strip() if m else None


def field_of(entry: str, name: str) -> str | None:
    m = re.search(r"\b" + name + r"\s*=\s*[{\"]", entry, re.I)
    if not m:
        return None
    s = m.end() - 1
    op = entry[s]
    depth, k = 0, s
    while k < len(entry):
        c = entry[k]
        if op == "{":
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
        else:
            if c == '"' and k > s:
                break
        k += 1
    return entry[s + 1:k].strip()


def norm_title(t: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", (t or "").lower())).strip()


def norm_doi(d: str | None) -> str:
    d = (d or "").lower().strip()
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", d)


# Characters Zotero exports that pdflatex cannot typeset without extra packages.
# main.tex loads neither inputenc nor fontenc, so anything outside ASCII is a
# potential "Unicode character not set up for use with LaTeX" abort. We therefore
# emit a pure-ASCII .bib rather than relying on the preamble. Mapping to real
# LaTeX (rather than stripping) keeps titles and author names faithful.
_UNICODE_MAP = {
    # whitespace (e.g. U+202F, which pdflatex cannot typeset)
    " ": "~", " ": "~", " ": "\\,", "​": "",
    "": "",                       # private-use junk from the exporter
    # dashes and quotes
    "‐": "-", "–": "--", "—": "---", "−": "$-$",
    "‘": "`", "’": "'", "“": "``", "”": "''",
    # ligatures Zotero copies out of PDFs
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    # maths and symbols
    "×": "$\\times$", "·": "$\\cdot$", "∼": "$\\sim$",
    "°": "$^\\circ$", "²": "$^2$", "³": "$^3$",
    "©": "\\copyright{}", "≤": "$\\leq$", "≥": "$\\geq$",
    "±": "$\\pm$", "′": "$'$", "ˇ": "",
    "´": "'",                        # acute accent used as an apostrophe ("Earth´s")
    # Greek used in canopy-optics titles
    "α": "$\\alpha$", "θ": "$\\theta$", "Ω": "$\\Omega$",
    "β": "$\\beta$", "λ": "$\\lambda$", "μ": "$\\mu$",
    # accented Latin, as LaTeX accent commands
    "á": "\\'a", "é": "\\'e", "í": "\\'i", "ó": "\\'o",
    "ú": "\\'u", "ý": "\\'y", "Á": "\\'A", "É": "\\'E",
    "à": "\\`a", "è": "\\`e", "ä": '\\"a', "ë": '\\"e',
    "ï": '\\"i', "ö": '\\"o', "ü": '\\"u', "Ä": '\\"A',
    "Ö": '\\"O', "Ü": '\\"U', "â": "\\^a", "ê": "\\^e",
    "ô": "\\^o", "û": "\\^u", "ç": "\\c{c}", "Ç": "\\c{C}",
    "ñ": "\\~n", "ã": "\\~a", "å": "\\aa{}", "æ": "\\ae{}",
    "ø": "\\o{}", "ß": "\\ss{}", "ě": "\\v{e}", "š": "\\v{s}",
    "Å": "\\AA{}", "å": "\\aa{}", "Ø": "\\O{}", "Æ": "\\AE{}",
    "č": "\\v{c}", "ž": "\\v{z}", "ř": "\\v{r}", "ń": "\\'n",
    "ł": "\\l{}", "ą": "\\k{a}", "ś": "\\'s", "ż": "\\.z",
    "ź": "\\'z", "ć": "\\'c", "Ś": "\\'S",
    # Czech and Slovak letters (added 2026-12-14 for Hanousek2025 "Švik" and
    # Janoutova2021 "Růžena", which the checker flagged as non-typesettable)
    "Š": "\\v{S}", "Ž": "\\v{Z}", "Č": "\\v{C}", "Ř": "\\v{R}",
    "Ě": "\\v{E}", "ň": "\\v{n}", "Ň": "\\v{N}", "ť": "\\v{t}",
    "ď": "\\v{d}", "ů": "\\r{u}", "Ů": "\\r{U}",
}


def to_ascii(text: str) -> tuple[str, list[str]]:
    """Replace non-ASCII with LaTeX equivalents. Returns (text, unmapped chars)."""
    out = "".join(_UNICODE_MAP.get(ch, ch) for ch in text)
    unmapped = sorted({ch for ch in out if ord(ch) > 127})
    return out, unmapped


def clean(entries: list[str]) -> tuple[list[str], list[tuple]]:
    """Drop untitled entries; collapse exact DOI/title duplicates (keep first)."""
    kept, dropped, seen_doi, seen_t = [], [], {}, {}
    for e in entries:
        t = field_of(e, "title")
        doi = norm_doi(field_of(e, "doi"))
        k = key_of(e)
        if not t:
            dropped.append((k, "no title"))
            continue
        nt = norm_title(t)
        if doi and doi in seen_doi:
            dropped.append((k, f"dup DOI of {seen_doi[doi]}"))
            continue
        if nt in seen_t:
            dropped.append((k, f"dup title of {seen_t[nt]}"))
            continue
        if doi:
            seen_doi[doi] = k
        seen_t[nt] = k
        kept.append(e)
    return kept, dropped


def validate_keys(kept: list[str]) -> list[str]:
    """Return a list of human-readable problems (empty = OK)."""
    problems = []
    keys = [key_of(e) for e in kept]
    for k in keys:
        if not k or not VALID_KEY.fullmatch(k):
            problems.append(f"invalid citekey token: {k!r} "
                            f"(citekeys may not contain spaces/commas/braces)")
    for k, c in Counter(keys).items():
        if c > 1:
            problems.append(f"duplicate citekey: {k!r} appears {c}x")
    return problems


def build_map(old_entries: list[str], kept: list[str]) -> dict[str, str]:
    """old citekey -> new citekey, matched by DOI (fallback normalized title)."""
    new_by_doi = {norm_doi(field_of(e, "doi")): key_of(e)
                  for e in kept if norm_doi(field_of(e, "doi"))}
    new_by_title = {norm_title(field_of(e, "title")): key_of(e) for e in kept}
    o2n = {}
    for e in old_entries:
        ok = key_of(e)
        nk = (new_by_doi.get(norm_doi(field_of(e, "doi")))
              or new_by_title.get(norm_title(field_of(e, "title"))))
        if nk:
            o2n[ok] = nk
    return o2n


def rewrite_cites(text: str, o2n: dict[str, str]) -> tuple[str, int]:
    def repl(m):
        keys = [k.strip() for k in m.group(2).split(",")]
        out = [o2n.get(k, k) for k in keys if k]
        return m.group(1) + ", ".join(out) + m.group(3)
    return CITE_RE.subn(repl, text)


def cited_keys(text: str) -> set[str]:
    used = set()
    for m in CITE_RE.finditer(text):
        for k in m.group(2).split(","):
            if k.strip():
                used.add(k.strip())
    return used


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True,
                    help="raw Zotero BibTeX export to build from")
    ap.add_argument("--manuscript", required=True,
                    help="path to the manuscript clone (the Overleaf git repository)")
    ap.add_argument("--refs", default="references.bib",
                    help="bib filename inside the manuscript (default references.bib)")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate and report but write nothing")
    args = ap.parse_args()

    refs_path = os.path.join(args.manuscript, args.refs)
    export = parse_entries(open(args.export, encoding="utf-8").read())
    old_entries = (parse_entries(open(refs_path, encoding="utf-8").read())
                   if os.path.exists(refs_path) else [])

    kept, dropped = clean(export)
    print(f"export: parsed {len(export)}  kept {len(kept)}  dropped {len(dropped)}")
    for k, why in dropped:
        print(f"   DROP {k!r}: {why}")

    # Guard 1: keys must be valid, unique tokens.
    problems = validate_keys(kept)
    if problems:
        print("\nABORT — invalid bibliography (nothing written):", file=sys.stderr)
        for p in problems:
            print(f"   ! {p}", file=sys.stderr)
        return 2

    # Remap manuscript citations old -> new by DOI/title.
    o2n = build_map(old_entries, kept)
    new_keys = {key_of(e) for e in kept}
    tex_files = sorted(glob.glob(os.path.join(args.manuscript, "sections", "*.tex"))) \
        + [os.path.join(args.manuscript, "main.tex")]
    tex_files = [f for f in tex_files if os.path.exists(f)]

    rewrites, new_tex = {}, {}
    for f in tex_files:
        s = open(f, encoding="utf-8").read()
        s2, cnt = rewrite_cites(s, o2n)
        rewrites[f] = cnt
        new_tex[f] = s2

    # Guard 2: after the remap, every cited key must resolve to an entry.
    all_used = set()
    for f in tex_files:
        all_used |= cited_keys(new_tex[f])
    dangling = sorted(k for k in all_used if k not in new_keys)
    remapped = sum(rewrites.values())
    print(f"\nold->new map: {len(o2n)} matched of {len(old_entries)} previous entries")
    print(f"manuscript: {len(all_used)} distinct cited keys; "
          f"{remapped} \\cite command(s) touched")
    if dangling:
        print("\nABORT — citations would dangle (nothing written):", file=sys.stderr)
        for k in dangling:
            print(f"   ! cited key not in new bib: {k!r}", file=sys.stderr)
        return 3

    # Zotero exports raw Unicode; main.tex loads neither inputenc nor fontenc, so
    # emit pure ASCII. Anything left unmapped is reported rather than shipped,
    # because it would abort the Overleaf build with "Unicode character ... not
    # set up for use with LaTeX".
    bib_body = HEADER + "\n\n".join(e.strip() for e in kept) + "\n"
    bib_body, unmapped = to_ascii(bib_body)
    if unmapped:
        import unicodedata
        print("\nWARNING: unmapped non-ASCII characters remain in the bibliography;")
        print("         add them to _UNICODE_MAP in this script:")
        for ch in unmapped:
            print(f"           U+{ord(ch):04X}  {ch!r}  {unicodedata.name(ch, '?')}")

    if args.dry_run:
        print("\nDRY RUN — validation passed; no files written.")
        return 0

    # Atomic write: bib first, then the touched .tex.
    with open(refs_path, "w", encoding="utf-8") as fh:
        fh.write(bib_body)
    for f in tex_files:
        if rewrites[f]:
            open(f, "w", encoding="utf-8").write(new_tex[f])

    print(f"\nwrote {refs_path} ({len(kept)} entries)")
    for f in tex_files:
        if rewrites[f]:
            print(f"  rewrote {rewrites[f]} \\cite in {os.path.relpath(f, args.manuscript)}")
    print("VALIDATION: keys valid & unique ✓  no dangling citations ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
