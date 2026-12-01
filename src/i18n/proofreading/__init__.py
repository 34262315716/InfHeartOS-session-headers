"""Local translation proofreading; no provider calls or installed-source writes."""
from pathlib import Path

INDEX_PATH = Path(__file__).with_name("catalog.json")
# The index is generated, never committed: translator builds embed it, release packages
# omit it, and a checkout has it after running tools/build_translation_index.py.
INDEX_PACKAGED = INDEX_PATH.is_file()
