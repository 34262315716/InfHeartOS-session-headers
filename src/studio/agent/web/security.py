"""Deterministic URL and content guards for web fetch."""

from __future__ import annotations

import codecs
import hashlib
import ipaddress
import json
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import WebError


_BLOCKED_HOSTS = {
    "metadata",
    "metadata.google.internal",
    "metadata.aws.internal",
    "instance-data",
}
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "msclkid",
}
_SPACE_RE = re.compile(r"[^\S\n]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"[\w\u3400-\u9fff]+", re.UNICODE)
_URL_TRAILING_PUNCTUATION = ".,;:!?]}>\"'"
_CHARSET_RE = re.compile(
    r"(?:^|;)\s*charset\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|([^;\s]+))",
    re.IGNORECASE,
)
_BOM_ENCODINGS = (
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_BE, "utf-16"),
    (codecs.BOM_UTF16_LE, "utf-16"),
)
_DETECTED_ENCODINGS = {
    "ascii",
    "big5",
    "big5hkscs",
    "cp1250",
    "cp1251",
    "cp1252",
    "cp1253",
    "cp1254",
    "cp1255",
    "cp1256",
    "cp1257",
    "cp1258",
    "cp932",
    "cp949",
    "euc_jp",
    "euc_kr",
    "gb18030",
    "gb2312",
    "gbk",
    "iso8859-1",
    "iso8859-2",
    "iso8859-5",
    "iso8859-6",
    "iso8859-7",
    "iso8859-8",
    "iso8859-9",
    "koi8-r",
    "shift_jis",
    "utf-8",
    "utf-16",
    "utf-16-be",
    "utf-16-le",
    "utf-32",
    "utf-32-be",
    "utf-32-le",
}


@dataclass(frozen=True)
class ResolvedPublicURL:
    url: str
    scheme: str
    hostname: str
    port: int
    addresses: tuple[str, ...]


def canonicalize_url(url: str) -> str:
    """Normalize a public-result URL without changing its resource identity."""

    raw = str(url or "").strip()
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").rstrip(".").lower()
    if scheme not in {"http", "https"} or not hostname:
        return ""
    try:
        hostname = hostname.encode("idna").decode("ascii")
    except UnicodeError:
        return ""
    host = f"[{hostname}]" if ":" in hostname else hostname
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = host if port is None or default_port else f"{host}:{port}"
    query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.lower().startswith("utm_")
            and key.lower() not in _TRACKING_QUERY_KEYS
        ],
        doseq=True,
    )
    return urlunsplit((scheme, netloc, parts.path or "/", query, ""))


def canonicalize_text_url(value: str) -> str:
    """Canonicalize a URL captured from prose without breaking balanced parentheses."""

    raw = str(value or "").strip().rstrip(_URL_TRAILING_PUNCTUATION)
    while raw.endswith(")") and raw.count(")") > raw.count("("):
        raw = raw[:-1]
    return canonicalize_url(raw)


def normalize_domain(value: str) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"//{raw}"
    try:
        hostname = urlsplit(raw).hostname or ""
    except ValueError:
        return ""
    hostname = hostname.rstrip(".").lower().removeprefix("*.")
    try:
        return hostname.encode("idna").decode("ascii")
    except UnicodeError:
        return ""


def domain_allowed(
    url: str,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
) -> bool:
    hostname = (urlsplit(url).hostname or "").rstrip(".").lower()
    allowed = tuple(filter(None, (normalize_domain(value) for value in allowed_domains)))
    blocked = tuple(filter(None, (normalize_domain(value) for value in blocked_domains)))

    def matches(domain: str) -> bool:
        return hostname == domain or hostname.endswith(f".{domain}")

    if allowed and not any(matches(domain) for domain in allowed):
        return False
    return not any(matches(domain) for domain in blocked)


def validate_public_http_url(
    url: str,
    *,
    resolver=socket.getaddrinfo,
    resolve_host: bool = True,
) -> str:
    """Return a canonical URL only when every resolved address is public."""

    return resolve_public_http_url(
        url,
        resolver=resolver,
        resolve_host=resolve_host,
    ).url


def resolve_public_http_url(
    url: str,
    *,
    resolver=socket.getaddrinfo,
    resolve_host: bool = True,
) -> ResolvedPublicURL:
    """Resolve once and retain the validated addresses for a pinned connection."""

    try:
        original = urlsplit(str(url or "").strip())
    except ValueError as exc:
        raise WebError("Only valid HTTP(S) URLs can be fetched", code="invalid_url") from exc
    if original.username is not None or original.password is not None:
        raise WebError("URLs with embedded credentials are not allowed", code="invalid_url")
    canonical = canonicalize_url(url)
    if not canonical:
        raise WebError("Only valid HTTP(S) URLs can be fetched", code="invalid_url")
    parts = urlsplit(canonical)
    hostname = (parts.hostname or "").rstrip(".").lower()
    if (
        hostname in _BLOCKED_HOSTS
        or hostname == "localhost"
        or hostname.endswith(_BLOCKED_HOST_SUFFIXES)
    ):
        raise WebError("Local and private hosts cannot be fetched", code="blocked_url")
    try:
        literal_address = ipaddress.ip_address(hostname.partition("%")[0])
    except ValueError:
        literal_address = None
    if literal_address is not None:
        if not literal_address.is_global:
            raise WebError(
                "Local and private network addresses cannot be fetched",
                code="blocked_url",
            )
        return ResolvedPublicURL(
            canonical,
            parts.scheme,
            hostname,
            parts.port or (443 if parts.scheme == "https" else 80),
            (str(literal_address),),
        )
    if not resolve_host:
        return ResolvedPublicURL(
            canonical,
            parts.scheme,
            hostname,
            parts.port or (443 if parts.scheme == "https" else 80),
            (),
        )
    try:
        records = resolver(hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except OSError as exc:
        raise WebError(f"Unable to resolve web host '{hostname}'", code="dns_error") from exc
    addresses = tuple(
        dict.fromkeys(
            str(record[4][0]).partition("%")[0]
            for record in records
            if len(record) >= 5 and record[4]
        )
    )
    if not addresses:
        raise WebError(f"Unable to resolve web host '{hostname}'", code="dns_error")
    try:
        parsed = tuple(ipaddress.ip_address(address) for address in addresses)
    except ValueError as exc:
        raise WebError(f"Web host '{hostname}' resolved unexpectedly", code="dns_error") from exc
    if any(not address.is_global for address in parsed):
        raise WebError("Local and private network addresses cannot be fetched", code="blocked_url")
    return ResolvedPublicURL(
        canonical,
        parts.scheme,
        hostname,
        parts.port or (443 if parts.scheme == "https" else 80),
        tuple(str(address) for address in parsed),
    )


class _HTMLMetaEncodingParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.encoding = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        if self.encoding or tag.lower() != "meta":
            return
        attributes = {
            str(name).lower(): str(value or "")
            for name, value in attrs
        }
        declared = attributes.get("charset", "")
        if not declared and attributes.get("http-equiv", "").lower() == "content-type":
            declared = _content_type_charset(attributes.get("content", ""))
        self.encoding = _normalized_encoding(declared)


def _normalized_encoding(value: str) -> str:
    name = str(value or "").strip().strip("\"'")
    if not name:
        return ""
    try:
        return codecs.lookup(name).name
    except (LookupError, ValueError):
        return ""


def _content_type_charset(content_type: str) -> str:
    match = _CHARSET_RE.search(str(content_type or ""))
    if match is None:
        return ""
    return _normalized_encoding(next(value for value in match.groups() if value))


def _html_meta_encoding(payload: bytes) -> str:
    parser = _HTMLMetaEncodingParser()
    try:
        parser.feed(payload[:8_192].decode("latin-1"))
        parser.close()
    except (UnicodeError, ValueError):
        return ""
    return parser.encoding


def _detected_encoding(payload: bytes) -> str:
    try:
        from charset_normalizer import from_bytes

        match = from_bytes(payload).best()
    except (ImportError, LookupError, TypeError, ValueError):
        return ""
    encoding = _normalized_encoding(getattr(match, "encoding", "") if match else "")
    return encoding if encoding in _DETECTED_ENCODINGS else ""


def _decode_text(payload: bytes, content_type: str, mime: str) -> str:
    for marker, encoding in _BOM_ENCODINGS:
        if payload.startswith(marker):
            return payload.decode(encoding, errors="replace")

    encoding = _content_type_charset(content_type)
    if not encoding and mime in {"text/html", "application/xhtml+xml"}:
        encoding = _html_meta_encoding(payload)
    if encoding:
        return payload.decode(encoding, errors="replace")
    if mime == "application/json":
        return payload.decode("utf-8", errors="replace")
    try:
        return payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        encoding = _detected_encoding(payload)
        return payload.decode(encoding or "utf-8", errors="replace")


class _HTMLTextExtractor(HTMLParser):
    _HIDDEN_TAGS = {
        "aside",
        "canvas",
        "footer",
        "header",
        "nav",
        "noscript",
        "script",
        "style",
        "svg",
        "template",
    }
    _BLOCK_TAGS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._hidden_depth = 0
        self._title_depth = 0
        self._parts: list[str] = []
        self._title_parts: list[str] = []

    def handle_starttag(self, tag: str, _attrs) -> None:
        name = tag.lower()
        if name in self._HIDDEN_TAGS:
            self._hidden_depth += 1
        if name == "title":
            self._title_depth += 1
        if not self._hidden_depth and name in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        name = tag.lower()
        if name == "title" and self._title_depth:
            self._title_depth -= 1
        if name in self._HIDDEN_TAGS and self._hidden_depth:
            self._hidden_depth -= 1
        if not self._hidden_depth and name in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._title_depth:
            self._title_parts.append(data)
            return
        if not self._hidden_depth:
            self._parts.append(data)

    def result(self) -> tuple[str, str]:
        return _clean_text(" ".join(self._title_parts)), _clean_text("".join(self._parts))


def extract_text_content(
    payload: bytes,
    content_type: str,
    *,
    max_chars: int,
    focus: str = "",
) -> tuple[str, str, bool, str]:
    """Decode and reduce one bounded textual response."""

    mime = content_type.partition(";")[0].strip().lower()
    text = _decode_text(payload, content_type, mime)
    title = ""
    if mime in {"text/html", "application/xhtml+xml"}:
        parser = _HTMLTextExtractor()
        parser.feed(text)
        parser.close()
        title, text = parser.result()
    elif mime == "application/json":
        try:
            text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        except ValueError:
            text = _clean_text(text)
    else:
        text = _clean_text(text)
    if focus:
        text = _focus_text(text, focus, max_chars)
    truncated = len(text) > max_chars
    text = text[:max_chars].rstrip()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return title, text, truncated, digest


def _clean_text(text: str) -> str:
    lines = [_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return _BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()


def _focus_text(text: str, focus: str, max_chars: int) -> str:
    tokens = {token.lower() for token in _WORD_RE.findall(focus) if len(token) > 1}
    if not tokens:
        return text
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    ranked = sorted(
        enumerate(paragraphs),
        key=lambda item: (
            -sum(item[1].lower().count(token) for token in tokens),
            item[0],
        ),
    )
    selected: list[tuple[int, str]] = []
    size = 0
    for index, paragraph in ranked:
        if selected and size + len(paragraph) + 2 > max_chars:
            continue
        selected.append((index, paragraph))
        size += len(paragraph) + 2
        if size >= max_chars:
            break
    return "\n\n".join(paragraph for _, paragraph in sorted(selected))


__all__ = [
    "canonicalize_url",
    "canonicalize_text_url",
    "domain_allowed",
    "extract_text_content",
    "normalize_domain",
    "ResolvedPublicURL",
    "resolve_public_http_url",
    "validate_public_http_url",
]
