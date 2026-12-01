import bpy

from ..i18n.translations.zh_HANS import SEQ_OPS_TCTX
from ..i18n import PROP_TCTX, DEFAULT_TCTX


class PublicPoll:
    @classmethod
    def poll(cls, context):
        return (
                context.space_data
                and context.space_data.type == 'SEQUENCE_EDITOR'
                and (context.selected_editable_strips or context.active_strip)
        )


class SequencerSplit(bpy.types.Operator, PublicPoll):
    bl_idname = "bas.seq_split"
    bl_label = "Split"
    bl_description = "Split selected strips at the playhead position"
    bl_translation_context = SEQ_OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        frame = context.scene.frame_current
        bpy.ops.sequencer.split(frame=frame, type='SOFT')
        return {"FINISHED"}


class SequencerTrim(bpy.types.Operator, PublicPoll):
    bl_idname = "bas.seq_trim"
    bl_label = "Trim"
    bl_description = "Trim strip at playhead, optionally ripple adjacent strips"
    bl_translation_context = SEQ_OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(
        name="Direction",
        items=[
            ("LEFT", "Left", "Remove content before the playhead"),
            ("RIGHT", "Right", "Remove content after the playhead"),
        ],
        default="LEFT",
        options={"SKIP_SAVE"},
        translation_context=DEFAULT_TCTX,
    )
    ripple: bpy.props.BoolProperty(
        name="Ripple",
        description="Ripple adjacent strips to close gap",
        default=False,
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )

    def execute(self, context):
        scene = context.scene
        frame = scene.frame_current
        seq_editor = scene.sequence_editor
        if not seq_editor:
            return {"CANCELLED"}

        strips_iter = getattr(seq_editor, 'strips_all', None) or getattr(seq_editor, 'sequences_all', [])

        selected = [s for s in context.selected_editable_strips if s.frame_final_start < frame < s.frame_final_end]

        #并不是删除操作,而是将时间起始或是偏移修改到游标帧
        if self.direction == "LEFT":
            selected.sort(key=lambda s: s.frame_final_start)
            for strip in selected:
                left_neighbor = self._find_left_neighbor(strips_iter, strip)
                gap = frame - strip.frame_final_start
                orig_end = strip.frame_final_end

                strip.frame_offset_start += gap

                # strip.frame_start = left_neighbor.frame_final_end if (self.ripple and left_neighbor) else frame
                if self.ripple and left_neighbor:
                    for s in strips_iter:
                        if s == strip or s.channel != strip.channel:
                            continue
                        if orig_end > s.frame_final_start:
                            s.frame_start += gap
        else:
            selected.sort(key=lambda s: s.frame_final_end, reverse=True)
            for strip in selected:
                right_neighbor = self._find_right_neighbor(strips_iter, strip)
                trim_amount = strip.frame_final_end - frame
                strip.frame_offset_end += trim_amount

                if self.ripple and right_neighbor:
                    right_neighbor.frame_start = strip.frame_final_end

        return {"FINISHED"}

    @staticmethod
    def _find_left_neighbor(strips_iter, target_strip):
        best = None
        for s in strips_iter:
            if s == target_strip or s.channel != target_strip.channel:
                continue
            if s.frame_final_end <= target_strip.frame_final_start:
                if best is None or s.frame_final_end > best.frame_final_end:
                    best = s
        return best

    @staticmethod
    def _find_right_neighbor(strips_iter, target_strip):
        best = None
        for s in strips_iter:
            if s == target_strip or s.channel != target_strip.channel:
                continue
            if s.frame_final_start >= target_strip.frame_final_end:
                if best is None or s.frame_final_start < best.frame_final_start:
                    best = s
        return best


class SequencerMirror(bpy.types.Operator, PublicPoll):
    bl_idname = "bas.seq_mirror"
    bl_label = "Mirror"
    bl_description = "Flip selected strips horizontally and/or vertically"
    bl_translation_context = SEQ_OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(
        name="Direction",
        items=[
            ("X", "Horizontal", "Flip horizontally"),
            ("Y", "Vertical", "Flip vertically"),
            ("BOTH", "Both Directions", "Flip both directions"),
        ],
        default="X",
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )

    def execute(self, context):
        count = 0
        for strip in context.selected_editable_strips:
            if self.direction in ("X", "BOTH") and hasattr(strip, "use_flip_x"):
                strip.use_flip_x = not strip.use_flip_x
                count += 1
            if self.direction in ("Y", "BOTH") and hasattr(strip, "use_flip_y"):
                strip.use_flip_y = not strip.use_flip_y
                count += 1

        if count == 0:
            self.report({"WARNING"}, "No strips support flip")
            return {"CANCELLED"}
        return {"FINISHED"}


class SequencerMatchFrameRange(bpy.types.Operator, PublicPoll):
    bl_idname = "bas.seq_match_frame_range"
    bl_label = "Match Frame Range"
    bl_description = "Set scene frame range to match sequence duration"
    bl_translation_context = SEQ_OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        seq_editor = scene.sequence_editor
        strips_iter = getattr(seq_editor, 'strips_all', None) or getattr(seq_editor, 'sequences_all', [])

        if not strips_iter:
            self.report({"WARNING"}, "No strips in sequence")
            return {"CANCELLED"}

        frame_start = min(s.frame_final_start for s in strips_iter)
        frame_end = max(s.frame_final_end for s in strips_iter)

        scene.frame_start = frame_start
        scene.frame_end = frame_end

        self.report({"INFO"}, "Frame range: %d-%d" % (frame_start, frame_end))
        return {"FINISHED"}
