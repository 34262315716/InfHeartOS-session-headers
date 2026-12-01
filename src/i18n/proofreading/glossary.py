"""Small translator-owned glossary; suggestions never replace text automatically."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from .model import LOCALES, digest
from .store import atomic_json


@dataclass(frozen=True)
class Term:
    source: str
    translation: str
    locale: str
    note: str = ""

    @property
    def key(self) -> str:
        return self.locale + ":" + self.source.casefold()

    def matches(self, source: str) -> bool:
        return bool(re.search(r"(?<!\w)" + re.escape(self.source) + r"(?!\w)", source, re.IGNORECASE))


class Glossary:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.terms: dict[str, Term] = {}
        if path.exists():
            self.terms = self.read(path)

    @staticmethod
    def read(path: Path) -> dict[str, Term]:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("format_version") != 1 or data.get("kind") != "glossary":
            raise ValueError("Unsupported glossary")
        terms: dict[str, Term] = {}
        for row in data["terms"]:
            term = Term(**row)
            if (term.locale not in LOCALES or not isinstance(term.note, str) or
                    not isinstance(term.source, str) or not term.source.strip() or
                    not isinstance(term.translation, str) or not term.translation.strip()):
                raise ValueError("Invalid glossary term")
            if term.key in terms:
                raise ValueError("Duplicate glossary term")
            terms[term.key] = term
        return terms

    def export(self, path: Path) -> None:
        rows = [asdict(term) for term in sorted(self.terms.values(), key=lambda term: term.key)]
        atomic_json(path, dict(format_version=1, kind="glossary", terms=rows,
                               fingerprint=digest(json.dumps(rows, ensure_ascii=False, sort_keys=True))))

    def save(self, term: Term) -> None:
        previous = self.terms.copy()
        self.terms[term.key] = term
        try:
            self.export(self.path)
        except OSError:
            self.terms = previous
            raise

    def suggestions(self, source: str, locale: str) -> tuple[Term, ...]:
        return tuple(term for term in self.terms.values() if term.locale == locale and term.matches(source))
