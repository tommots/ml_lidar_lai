"""Comment removal for the public preview (``lai_viewer preview``): JavaScript, CSS and HTML.

The preview ships the viewer's web files without their comments, which hold development notes.
Only comments are removed: code, strings, template literals and regular expressions stay
byte-identical, and a line that held only a comment is dropped. A block comment that spans lines
becomes one line break, so automatic semicolon insertion sees the same line structure. A template
literal marked as shader code (``/* glsl */`` right before it) also loses its GLSL comments.

``js_tokens`` splits JavaScript into its significant tokens (no comments, no whitespace); the
preview checks that the stripped file has the same tokens as the original, and the browser check
then runs it.
"""
from __future__ import annotations

import re

# a '/' after these starts a regular expression, after anything else it divides
_REGEX_AFTER_PUNCT = set("(,=:[!&|?{};+-*%<>~^")
_REGEX_AFTER_WORDS = {"return", "typeof", "instanceof", "in", "of", "new", "delete", "void", "throw",
                      "case", "do", "else", "yield", "await"}
_IDENT = re.compile(r"[A-Za-z_$0-9\u0080-\uffff]")


class StripError(ValueError):
    """The source could not be split into tokens (an unterminated string, comment or literal)."""


def _pieces(src: str, i: int = 0, in_template_expr: bool = False):
    """Yield (kind, text, end) for the JavaScript from ``src[i]``: kind is 'ws', 'comment',
    'string', 'template', 'regex', 'word' or 'punct'; ``end`` is the source index after the
    piece. Template literals come whole, the comments of their ${...} expressions removed.
    With ``in_template_expr`` the scan stops at the '}' that closes the expression and yields
    ('end', '', index of that brace)."""
    n = len(src)
    last = ""                            # last significant token: regex or division?
    depth = 0
    glsl = False                         # the next template literal is shader code

    def regex_ok() -> bool:
        return not last or last in _REGEX_AFTER_WORDS or (not _IDENT.match(last[-1])
                                                          and last[-1] in _REGEX_AFTER_PUNCT)

    while i < n:
        c = src[i]
        if c in " \t\r\n":
            j = i
            while j < n and src[j] in " \t\r\n":
                j += 1
            yield "ws", src[i:j], j
        elif src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            yield "comment", src[i:j], j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            if j < 0:
                raise StripError(f"unterminated block comment at {i}")
            j += 2
            glsl = src[i:j].replace(" ", "") == "/*glsl*/"
            yield "comment", src[i:j], j
            i = j
            continue
        elif c in "'\"":
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == "\\":
                    j += 1
                elif src[j] == "\n":
                    raise StripError(f"unterminated string at {i}")
                j += 1
            if j >= n:
                raise StripError(f"unterminated string at {i}")
            j += 1
            yield "string", src[i:j], j
            last = "s"
        elif c == "`":
            text, j = _template(src, i, glsl)
            yield "template", text, j
            last = "s"
        elif c == "/" and regex_ok():
            j, in_class = i + 1, False
            while j < n:
                d = src[j]
                if d == "\\":
                    j += 2
                    continue
                if d == "\n":
                    raise StripError(f"unterminated regular expression at {i}")
                if in_class:
                    in_class = d != "]"
                elif d == "[":
                    in_class = True
                elif d == "/":
                    break
                j += 1
            j += 1
            while j < n and _IDENT.match(src[j]):            # flags
                j += 1
            yield "regex", src[i:j], j
            last = "r"
        elif _IDENT.match(c):
            j = i
            while j < n and _IDENT.match(src[j]):
                j += 1
            last = src[i:j]
            yield "word", last, j
        else:
            if in_template_expr and c == "}" and depth == 0:
                yield "end", "", i
                return
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            j = i + 1
            last = c
            yield "punct", c, j
        if c not in " \t\r\n":
            glsl = False
        i = j
    if in_template_expr:
        raise StripError("unterminated template expression")


_GLSL_COMMENT = re.compile(r"[ \t]*(//[^\n]*|/\*.*?\*/)", re.S)


def _glsl(run: str) -> str:
    """Static shader text without its comments; lines left empty by that are dropped."""
    out = _GLSL_COMMENT.sub("\0", run)
    out = re.sub(r"\n[ \t]*\0[ \t]*(?=\n)", "", out)        # comment-only lines
    return out.replace("\0", "")


def _template(src: str, i: int, glsl: bool = False) -> tuple[str, int]:
    """The template literal starting at ``src[i] == '`'`` with the comments of its ${...}
    expressions removed (and, for shader code, the GLSL comments of its text); returns (text,
    source index after the closing backtick)."""
    out, run, j, n = ["`"], [], i + 1, len(src)

    def flush() -> None:
        text = "".join(run)
        out.append(_glsl(text) if glsl else text)
        run.clear()

    while j < n:
        d = src[j]
        if d == "\\":
            run.append(src[j:j + 2])
            j += 2
        elif d == "`":
            flush()
            out.append("`")
            return "".join(out), j + 1
        elif src.startswith("${", j):
            flush()
            pieces, end = [], None
            for kind, text, k in _pieces(src, j + 2, in_template_expr=True):
                if kind == "end":
                    end = k
                    break
                pieces.append((kind, text))
            out.append("${" + _join(pieces) + "}")
            j = end + 1
        else:
            run.append(d)
            j += 1
    raise StripError(f"unterminated template literal at {i}")


_ALONE = "\0"                            # marks a line that held only a comment


def _join(pieces) -> str:
    """Pieces back to text without their comments: a comment alone on its line(s) takes the
    line with it; a // comment after code takes the spaces before it; an inline block comment
    becomes a space, or a line break if it spanned lines."""
    out: list[str] = []
    for kind, text in pieces:
        if kind != "comment":
            out.append(text)
            continue
        while out and out[-1].strip(" \t") == "" and "\n" not in out[-1]:
            out.pop()                    # spaces before the comment
        if not out or out[-1].endswith("\n") or (out[-1].strip(" \t\r\n") == "" and "\n" in out[-1]):
            if out and "\n" in out[-1]:
                out[-1] = out[-1][:out[-1].rfind("\n") + 1]     # drop the indentation
            out.append(_ALONE)
        elif text.startswith("/*"):
            out.append("\n" if "\n" in text else " ")
    return "".join(out)


def strip_js(src: str) -> str:
    """JavaScript without comments (see the module docstring)."""
    out = _join((k, t) for k, t, _ in _pieces(src))
    out = re.sub(_ALONE + r"[ \t]*(\r?\n)?", "", out)
    return out.strip("\n") + "\n"


def js_tokens(src: str) -> list[str]:
    """The significant tokens of JavaScript: no whitespace, no comments (also none inside the
    template literals' expressions)."""
    return [t for k, t, _ in _pieces(src) if k not in ("ws", "comment")]


_CSS = re.compile(r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(/\*.*?\*/)""", re.S)


def strip_css(src: str) -> str:
    """CSS without comments; a line that held only a comment is dropped."""
    out = _CSS.sub(lambda m: m.group(1) if m.group(1) else _ALONE, src)
    out = re.sub(r"(?m)^[ \t]*" + _ALONE + r"[ \t]*\r?\n", "", out)
    out = re.sub(r"[ \t]*" + _ALONE, "", out)
    return out.strip("\n") + "\n"


_HTML = re.compile(r"(<script\b[^>]*>)(.*?)(</script>)|(<style\b[^>]*>)(.*?)(</style>)|(<!--.*?-->)",
                   re.S | re.I)
_JSON_SCRIPT = re.compile(r"""type\s*=\s*["'](importmap|application/(ld\+)?json)["']""", re.I)


def strip_html(src: str) -> str:
    """HTML without comments: <!-- --> outside scripts and styles, and the comments of inline
    scripts (not of JSON blocks such as the import map) and styles."""
    def sub(m: re.Match) -> str:
        if m.group(1) is not None:
            body = m.group(2)
            if body.strip() and not _JSON_SCRIPT.search(m.group(1)):
                body = "\n" + strip_js(body)
            return m.group(1) + body + m.group(3)
        if m.group(4) is not None:
            return m.group(4) + "\n" + strip_css(m.group(5)) + m.group(6)
        return _ALONE
    out = _HTML.sub(sub, src)
    out = re.sub(r"(?m)^[ \t]*" + _ALONE + r"[ \t]*\r?\n", "", out)
    out = out.replace(_ALONE, "")
    return out.strip("\n") + "\n"


def strip_file(name: str, text: str) -> str:
    """Strip by file type (.js, .mjs, .css, .html); other text is returned unchanged."""
    low = name.lower()
    if low.endswith((".js", ".mjs")):
        return strip_js(text)
    if low.endswith(".css"):
        return strip_css(text)
    if low.endswith((".html", ".htm")):
        return strip_html(text)
    return text
