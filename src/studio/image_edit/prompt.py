"""Compose the editing prompt from mask layer descriptions.

Layout mirrors how Codex references attached images by index: the base
image is announced first, every mask layer is numbered in upload order,
extra references follow, and a closing constraint protects unmarked areas.
The composed text is submitted verbatim; the generation pipeline expands
no tokens on this path.
"""
from __future__ import annotations

from .layers import EditSession
from .guide_image import layer_hex, layer_spots, spatial_guide_regions
from .reference_mentions import expand_reference_mentions
from .region_location import describe_location

_BASE_LINE = "Image 1 is the base image to edit."
_GUIDE_RULE = (
    "Image 2 is an exact-size PNG colour mask aligned pixel-for-pixel with Image 1. "
    "Solid black (#000000) means no edit. Every other solid colour is a region "
    "listed below; match the region by its exact HEX value, never by visual order."
)
_MASK_USAGE_LINE = (
    "Apply each instruction only to pixels whose Image 2 colour matches its listed HEX value, "
    "at the listed location. Do not copy mask colours into the result. "
    "An instruction describes only what belongs inside its own marked area: never apply it to "
    "similar features elsewhere in Image 1 (for example the same feature in another view or on "
    "another object), and never move the change to a different place."
)
_REGION_LINE = "Image {index} marks region {region}: {description}"
_REFERENCE_LINE = "Image {index} is an additional reference image: {name}."
_GLOBAL_LINE = "Overall instruction: {description}"
_CLOSING_LINE = (
    "Apply every region instruction only to its colored area in Image 2. "
    "Do not copy the guide markings into the result. Keep all unmarked content unchanged."
)
_GLOBAL_CLOSING_LINE = (
    "Apply the overall instruction to the whole image. Apply region instructions "
    "only to their colored areas in Image 2; do not copy guide markings into the result. "
    "Preserve unmarked areas except where "
    "the overall instruction explicitly requests a change."
)


def compose_edit_prompt(session: EditSession) -> str:
    """Build the final prompt from the session state.

    Image indices follow upload order. Region labels retain the visible
    layer-row numbers, including gaps left by empty or erased layers.
    """
    uploadable_layers = session.uploadable_layers
    lines: list[str] = [_BASE_LINE]
    if uploadable_layers:
        lines.extend((_GUIDE_RULE, _MASK_USAGE_LINE))
    reference_paths = tuple(session.reference_paths)
    first_reference_index = 3
    spots = layer_spots(session) if uploadable_layers else ()
    for position, layer in enumerate(uploadable_layers):
        region = session.region_number(layer)
        description = expand_reference_mentions(
            layer.description.strip(), reference_paths, first_reference_index,
        ) or "(no description given)"
        location = describe_location(spots[position])
        anchor = f"; location: {location}" if location else ""
        lines.append(
            f"Image 2 marks region {region}: {description} (exact HEX colour: {layer_hex(position)}{anchor})"
        )
    if uploadable_layers:
        for guide_region in spatial_guide_regions(session):
            if len(guide_region.layer_positions) <= 1:
                continue
            regions = tuple(session.region_number(uploadable_layers[index]) for index in guide_region.layer_positions)
            lines.append(
                f"Overlap colour {guide_region.color_hex} means layers {regions} overlap; apply those instructions "
                "in layer order within those pixels."
            )
    for offset, path in enumerate(reference_paths):
        name = _reference_name(path, offset)
        lines.append(_REFERENCE_LINE.format(index=3 + offset, name=name))
    global_prompt = expand_reference_mentions(
        session.global_prompt.strip(), reference_paths, first_reference_index,
    )
    if global_prompt:
        lines.append(_GLOBAL_LINE.format(description=global_prompt))
    lines.append(_GLOBAL_CLOSING_LINE if global_prompt else _CLOSING_LINE)
    return "\n".join(lines)


def compose_whole_image_prompt(session: EditSession) -> str:
    """Preserve the native whole-image description and resolve ordered @ references."""
    return expand_reference_mentions(
        session.global_prompt.strip(), tuple(session.reference_paths), 2,
    )


def _reference_name(path: str, offset: int) -> str:
    tail = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return tail or f"reference {offset + 1}"
