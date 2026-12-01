import bpy
from ..i18n import PROP_TCTX


class OnlineUpdate:
    expand_update_log: bpy.props.BoolProperty(
        name="Expand Update Log",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    auto_check_updates: bpy.props.BoolProperty(
        name="Check for updates on startup",
        description="Request version information in the background after Blender starts; nothing is downloaded automatically",
        default=True,
        translation_context=PROP_TCTX,
    )
    update_reveal_enabled: bpy.props.BoolProperty(
        name="Show the new release presentation",
        description="Present a newly published version when Studio opens; otherwise only a header dot appears",
        default=True,
        translation_context=PROP_TCTX,
    )
    skipped_update_version: bpy.props.StringProperty(
        name="Skipped version",
        description="The release presentation is not shown again for this version",
        default="",
        translation_context=PROP_TCTX,
    )
