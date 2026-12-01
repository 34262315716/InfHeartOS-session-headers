"""Translation contexts shared by the Simplified Chinese catalogs."""

PROP_TCTX = "BlenderAIStudioPropTCTX"
PANEL_TCTX = "BlenderAIStudioPanelTCTX"
OPS_TCTX = "BlenderAIStudioOperatorTCTX"
STUDIO_TCTX = "BlenderAIStudioSTUDIOTCTX"
SEQ_OPS_TCTX = "BlenderAIStudioSeqOpsTCTX"
# Blender's own default context ("*", same as none). A property built from Blender's everyday words
# (Left, Center, View, Min…) passes it to keep Blender's translations when the add-on's property context
# uses the same word in another sense.
DEFAULT_TCTX = "*"
