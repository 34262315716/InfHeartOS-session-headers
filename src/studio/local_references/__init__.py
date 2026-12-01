"""Local reference identities and immutable, explicitly captured image regions.

The package itself has no Blender or image-library import side effects.  Capture
helpers are in ``imaging`` and run only after an explicit user pick, never in draw.
"""

from .models import normalize_local_reference, normalize_local_reference_semantic, normalize_point, normalize_rect

__all__ = ("normalize_local_reference", "normalize_local_reference_semantic", "normalize_point", "normalize_rect")
