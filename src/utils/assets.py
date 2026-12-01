from pathlib import Path

SOUNDS_ROOT = Path(__file__).parents[2] / "assets" / "sounds"
ICONS_ROOT = Path(__file__).parents[2] / "assets" / "icons"
STUDIO_ICONS_ROOT = ICONS_ROOT / "studio"
BLENDER_ICONS_ROOT = ICONS_ROOT / "blender"
SCATTER_ICONS_ROOT = ICONS_ROOT / "tools" / "scatter"
FONTS_ROOT = Path(__file__).parents[2] / "assets" / "fonts"


class Assets:
    _instance: "Assets | None" = None

    def __new__(cls) -> "Assets":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(cls) -> "Assets":
        return cls._instance or cls()

    def get_sound_path(self) -> Path:
        return SOUNDS_ROOT

    def get_sound_categories(self) -> list[str]:
        return [d.name for d in SOUNDS_ROOT.iterdir() if d.is_dir()]

    def get_icon_path(self) -> Path:
        return ICONS_ROOT

    def get_font_path(self) -> Path:
        return FONTS_ROOT
