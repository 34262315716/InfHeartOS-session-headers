"""Apply a catalog's reviewed translation updates (the block tools/apply_translation_patch.py writes)."""
from __future__ import annotations

Row = tuple[str, ...]
Key = tuple[str | None, str]


def _key(context: str | None, source: str) -> Key:
    # None, "" and every context starting with "*" are Blender's one default context.
    return (None if not context or context.startswith("*") else context, source)


def apply_updates(translations: tuple[Row, ...], updates: dict[Key, str]) -> tuple[Row, ...]:
    """Replace each updated text in place, in every spelling the catalog already uses for its context.

    Blender keeps the first default-context spelling it registers, so an update must reach all of them.
    Updating in place keeps a catalog's (context, source) keys, which Japanese and Korean must share; an
    update for a key the catalog lacks is added once.
    """
    wanted = {_key(context, source): text for (context, source), text in updates.items()}
    present: set[Key] = set()
    result: list[Row] = []
    for row in translations:
        key = _key(row[2] if len(row) > 2 else None, row[0])
        if key in wanted:
            present.add(key)
            row = (row[0], wanted[key], *row[2:])
        result.append(row)
    result.extend((source, text, context) for (context, source), text in updates.items()
                  if _key(context, source) not in present)
    return tuple(result)
