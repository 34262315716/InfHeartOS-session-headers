"""Fenced code block syntax highlighting with a small, shared token model.

The lexer is deliberately lightweight: it is a single pass over the source,
has no optional dependencies, and only runs while a Markdown layout is built.
Languages describe *what* a token is; :mod:`theme` owns the one shared color
palette.  Unsupported languages and exceptionally large blocks stay plain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

# Shared semantic token kinds.  These are tuple indexes rather than Enum
# instances because layout is a hot-ish path and only needs a color lookup.
PLAIN = 0
COMMENT = 1
STRING = 2
NUMBER = 3
KEYWORD = 4
TYPE = 5
BUILTIN = 6
CONSTANT = 7
OPERATOR = 8
TOKEN_COUNT = 9

_CACHE_MAX_CHARS = 24_000
_HIGHLIGHT_MAX_CHARS = 64_000

_IDENT_RE = re.compile(r"(?:[^\W\d]|\$)(?:\w|\$)*", re.UNICODE)
_NUMBER_RE = re.compile(
    r"(?:"
    r"0[xX][0-9A-Fa-f_]+"
    r"|0[bB][01_]+"
    r"|0[oO][0-7_]+"
    r"|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?[\d_]+)?[jJnN]?"
    r")"
)
_PREPROCESSOR_RE = re.compile(r"#[ \t]*[A-Za-z_]\w*")

_OPERATORS = frozenset("+-*/%=&|^~!<>?:.@\\")
_PUNCTUATION = frozenset("()[]{};,`")


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


@dataclass(frozen=True, slots=True)
class SyntaxSpan:
    text: str
    kind: int = PLAIN


@dataclass(frozen=True, slots=True)
class _Language:
    keywords: frozenset[str] = frozenset()
    types: frozenset[str] = frozenset()
    builtins: frozenset[str] = frozenset()
    constants: frozenset[str] = frozenset()
    line_comments: tuple[str, ...] = ()
    block_comments: tuple[tuple[str, str], ...] = ()
    quotes: tuple[str, ...] = ("'", '"')
    triple_strings: bool = False
    multiline_quotes: frozenset[str] = frozenset()
    preprocessor: bool = False


_PYTHON = _Language(
    keywords=_words(
        "and as assert async await break case class continue def del elif else except "
        "finally for from global if import in is lambda match nonlocal not or pass raise "
        "return try while with yield"
    ),
    types=_words(
        "bool bytearray bytes complex dict float frozenset int list memoryview object range set str tuple type"
    ),
    builtins=_words(
        "abs all any bin breakpoint callable chr compile dir divmod enumerate eval exec filter format "
        "getattr globals hasattr hash help hex id input isinstance issubclass iter len locals map "
        "max min next oct open ord pow print property repr reversed round setattr slice sorted sum "
        "super vars zip __import__"
    ),
    constants=_words("False None NotImplemented True Ellipsis"),
    line_comments=("#",),
    triple_strings=True,
)

_JS_KEYWORDS = _words(
    "as async await break case catch class const continue debugger default delete do else export "
    "extends finally for from function get if import in instanceof let new of return set static "
    "super switch throw try typeof var void while with yield"
)
_JAVASCRIPT = _Language(
    keywords=_JS_KEYWORDS,
    builtins=_words(
        "Array BigInt Boolean Date Error Function JSON Map Math Number Object Promise Proxy Reflect "
        "RegExp Set String Symbol WeakMap WeakSet console document globalThis window"
    ),
    constants=_words("false Infinity NaN null true undefined"),
    line_comments=("//",),
    block_comments=(("/*", "*/"),),
    quotes=("'", '"', "`"),
    multiline_quotes=frozenset(("`",)),
)
_TYPESCRIPT = _Language(
    keywords=_JS_KEYWORDS
    | _words(
        "abstract declare enum implements infer interface keyof namespace private protected public "
        "readonly satisfies type unknown"
    ),
    types=_words("any bigint boolean never number object string symbol unknown void"),
    builtins=_JAVASCRIPT.builtins,
    constants=_JAVASCRIPT.constants,
    line_comments=_JAVASCRIPT.line_comments,
    block_comments=_JAVASCRIPT.block_comments,
    quotes=_JAVASCRIPT.quotes,
    multiline_quotes=_JAVASCRIPT.multiline_quotes,
)

_JSON = _Language(constants=_words("false null true"), quotes=('"',))

_SHELL = _Language(
    keywords=_words(
        "case coproc do done elif else esac fi for function if in select then time until while"
    ),
    builtins=_words(
        "alias bg bind break builtin cd command continue declare dirs disown echo enable eval exec "
        "exit export fc fg getopts hash help history jobs kill let local logout mapfile popd printf "
        "pushd pwd read readarray readonly return set shift shopt source suspend test times trap type "
        "typeset ulimit umask unalias unset wait"
    ),
    constants=_words("false true"),
    line_comments=("#",),
    quotes=("'", '"', "`"),
    multiline_quotes=frozenset(("`",)),
)

_C_KEYWORDS = _words(
    "alignas alignof asm auto break case catch class const constexpr continue default delete do "
    "else enum explicit export extern for friend goto if inline namespace new noexcept operator "
    "private protected public register restrict return sizeof static struct switch template this "
    "thread_local throw try typedef typename union using virtual volatile while"
)
_C_TYPES = _words(
    "bool char char16_t char32_t char8_t double float int long short signed size_t unsigned void wchar_t"
)
_C_FAMILY = _Language(
    keywords=_C_KEYWORDS,
    types=_C_TYPES,
    constants=_words("false NULL nullptr true"),
    line_comments=("//",),
    block_comments=(("/*", "*/"),),
    preprocessor=True,
)

_GLSL = _Language(
    keywords=_C_KEYWORDS
    | _words(
        "attribute buffer coherent discard flat highp in inout invariant layout lowp mediump "
        "noperspective out patch precision readonly sample shared smooth subroutine uniform varying writeonly"
    ),
    types=_C_TYPES
    | _words(
        "bvec2 bvec3 bvec4 dmat2 dmat3 dmat4 dvec2 dvec3 dvec4 ivec2 ivec3 ivec4 mat2 mat3 mat4 "
        "sampler2D sampler2DArray sampler2DShadow sampler3D samplerCube uvec2 uvec3 uvec4 vec2 vec3 vec4"
    ),
    builtins=_words(
        "clamp cos cross dot fract length max min mix normalize pow reflect refract sin smoothstep step texture"
    ),
    constants=_words("false true"),
    line_comments=("//",),
    block_comments=(("/*", "*/"),),
    preprocessor=True,
)

_LANGUAGES = {
    "python": _PYTHON,
    "javascript": _JAVASCRIPT,
    "typescript": _TYPESCRIPT,
    "json": _JSON,
    "shell": _SHELL,
    "c-family": _C_FAMILY,
    "glsl": _GLSL,
}

_ALIASES: dict[str, str] = {}
for _canonical, _names in {
    "python": ("python", "py", "py3"),
    "javascript": ("javascript", "js", "jsx", "node"),
    "typescript": ("typescript", "ts", "tsx"),
    "json": ("json",),
    "shell": ("bash", "console", "sh", "shell", "zsh"),
    "c-family": ("c", "c++", "cc", "cpp", "cxx", "h", "hpp"),
    "glsl": ("frag", "glsl", "shader", "vert"),
}.items():
    for _name in _names:
        _ALIASES[_name] = _canonical


def canonical_language(info: str) -> str:
    """Return the supported language key from a Markdown fence info string."""
    value = info.strip().lower()
    if not value:
        return ""
    first = value.split(None, 1)[0].strip("{}")
    first = first.removeprefix(".").removeprefix("language-")
    return _ALIASES.get(first, "")


def should_highlight(info: str, text: str) -> bool:
    """Whether colored layout is worth building for this fenced block."""
    return bool(text) and len(text) <= _HIGHLIGHT_MAX_CHARS and bool(canonical_language(info))


def _append(out: list[tuple[int, list[str]]], text: str, kind: int) -> None:
    if not text:
        return
    if out and out[-1][0] == kind:
        out[-1][1].append(text)
    else:
        out.append((kind, [text]))


def _classify_identifier(spec: _Language, value: str) -> int:
    if value in spec.keywords:
        return KEYWORD
    if value in spec.types:
        return TYPE
    if value in spec.builtins:
        return BUILTIN
    if value in spec.constants:
        return CONSTANT
    return PLAIN


def _string_end(text: str, start: int, quote: str, triple: bool, multiline: bool) -> int:
    delimiter = quote * (3 if triple else 1)
    i = start + len(delimiter)
    n = len(text)
    while i < n:
        if text[i] == "\\":
            i = min(n, i + 2)
            continue
        if text.startswith(delimiter, i):
            return i + len(delimiter)
        if text[i] == "\n" and not (triple or multiline):
            return i
        i += 1
    return n


def _lex(language: str, text: str) -> tuple[SyntaxSpan, ...]:
    spec = _LANGUAGES[language]
    out: list[tuple[int, list[str]]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]

        marker = next((m for m in spec.line_comments if text.startswith(m, i)), "")
        if marker:
            end = text.find("\n", i + len(marker))
            end = n if end < 0 else end
            _append(out, text[i:end], COMMENT)
            i = end
            continue

        block = next((pair for pair in spec.block_comments if text.startswith(pair[0], i)), None)
        if block is not None:
            end = text.find(block[1], i + len(block[0]))
            end = n if end < 0 else end + len(block[1])
            _append(out, text[i:end], COMMENT)
            i = end
            continue

        if spec.preprocessor and ch == "#":
            match = _PREPROCESSOR_RE.match(text, i)
            if match is not None:
                _append(out, match.group(0), KEYWORD)
                i = match.end()
                continue

        if ch in spec.quotes:
            triple = spec.triple_strings and text.startswith(ch * 3, i)
            end = _string_end(text, i, ch, triple, ch in spec.multiline_quotes)
            _append(out, text[i:end], STRING)
            i = end
            continue

        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            match = _NUMBER_RE.match(text, i)
            if match is not None:
                _append(out, match.group(0), NUMBER)
                i = match.end()
                continue

        match = _IDENT_RE.match(text, i)
        if match is not None:
            value = match.group(0)
            _append(out, value, _classify_identifier(spec, value))
            i = match.end()
            continue

        if ch in _OPERATORS:
            end = i + 1
            while end < n and text[end] in _OPERATORS:
                end += 1
            _append(out, text[i:end], OPERATOR)
            i = end
            continue

        if ch in _PUNCTUATION:
            end = i + 1
            while end < n and text[end] in _PUNCTUATION:
                end += 1
            _append(out, text[i:end], PLAIN)
            i = end
            continue

        if ch.isspace():
            end = i + 1
            while end < n and text[end].isspace():
                end += 1
            _append(out, text[i:end], PLAIN)
            i = end
            continue

        _append(out, ch, PLAIN)
        i += 1

    return tuple(SyntaxSpan("".join(parts), kind) for kind, parts in out)


@lru_cache(maxsize=64)
def _highlight_cached(language: str, text: str) -> tuple[SyntaxSpan, ...]:
    return _lex(language, text)


def highlight_code(info: str, text: str) -> tuple[SyntaxSpan, ...]:
    """Tokenize supported fenced code while preserving the source exactly."""
    if not text:
        return ()
    language = canonical_language(info)
    if not language or len(text) > _HIGHLIGHT_MAX_CHARS:
        return (SyntaxSpan(text),)
    if len(text) <= _CACHE_MAX_CHARS:
        return _highlight_cached(language, text)
    return _lex(language, text)
