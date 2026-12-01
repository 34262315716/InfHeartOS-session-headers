from dataclasses import dataclass


@dataclass
class PriceCache:
    value: int | None = None
    dirty: bool = True
    version: int = -1

    def mark_dirty(self) -> None:
        self.dirty = True

    def is_valid(self, version: int) -> bool:
        return not self.dirty and self.version == version

    def update(self, value: int | None, version: int) -> int | None:
        self.value = value
        self.version = version
        self.dirty = False
        return value
