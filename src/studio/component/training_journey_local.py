"""Verified local actions shared by chapter lessons and personal training routes."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ...i18n import _T
from ..training.journey_scene import OBJECT_ID_PROP
from ..training.print_scene import create_badge, export_stl, write_report

if TYPE_CHECKING:
    from .training_journey import JourneyController

_ASSETS = Path(__file__).resolve().parents[3] / "assets" / "training"


class TrainingJourneyLocal:
    def _perform_local_capability(self: JourneyController) -> bool:
        step, attempt = self.step, self.attempt
        capability, event = step.capability_id, step.event_for(attempt.mode)
        if capability == "material.choose":
            self._material_need = "image"
            self.notice = "Choose a previous result, your own image, or course material."
        elif capability == "ui.observe":
            target = str(step.parameters.get("target", step.target_id))
            if target == "studio.entry":
                if attempt.checkpoint.get("studio_closed") and attempt.checkpoint.get("reopen_host_id") != self._host_id:
                    self._record(event)
                else:
                    self.notice = "Close Studio and reopen it from the 3D View AI entry before continuing."
            elif target == "studio.regions":
                regions = self.map_regions()
                if not regions:
                    raise ValueError("The interface guide is unavailable")
                key = regions[self._map_index][0]
                if key not in self.anchors:
                    self._reveal_map_region()
                else:
                    self._map_visited.add(self._map_index)
                    if len(self._map_visited) == len(regions):
                        self._record(event)
                    else:
                        self._map_index = next(i for i in range(len(regions)) if i not in self._map_visited)
                        self._reveal_map_region()
                        self._save_state()
            elif target in self.anchors:
                self._record(event)
            else:
                self.notice = "Open the indicated workspace or control to see its guide."
        elif capability == "scene.sample":
            image = self._selected_artifact or str(_ASSETS / "chronicle" / "emblem.jpg")
            obj = self._scene.add_sample(image)
            self._record(event, artifact_id=str(obj[OBJECT_ID_PROP]))
        elif capability == "practice.pause":
            self._save_state(reopen_host_id=self._host_id, studio_closed=False)
            self._record(event)
            self._pause()
            self.notice = "Close Studio, reopen it from the 3D View AI entry, then return here to continue."
        elif capability == "scene.create_badge":
            obj = create_badge(self._scene, step.parameters["dimensions"],
                str(step.parameters.get("name") or "Guild badge base"), f"{attempt.attempt_id}:{step.id}")
            self._scene.select_and_focus(self.app.context, object_id=str(obj[OBJECT_ID_PROP]))
            for area in self.app.context.window.screen.areas:
                if area.type == "VIEW_3D" and area.spaces.active.region_3d:
                    area.spaces.active.region_3d.view_distance = max(obj.dimensions) * 2.5
            self._record(event, artifact_id=str(obj[OBJECT_ID_PROP]))
        elif capability == "scene.check_print":
            obj = self._practice_object()
            path = self.store.checkpoint_dir() / ("print-check-" + uuid4().hex[:12] + ".json")
            report = write_report(self._scene, obj, path)
            self._save_state(print_report=str(path))
            dimensions = " × ".join(f"{v:.2f}" for v in report["dimensions_mm"])
            lines = (_T("Dimensions: {value} mm").format(value=dimensions),
                     _T("Thickness: {value} mm").format(value=report["thickness_mm"]),
                     _T("Non-manifold edges: {value}").format(value=report["nonmanifold_edges"]),
                     _T("Orientation conflicts: {value}").format(value=report["inconsistent_edges"]),
                     *report["issues"],
                     "Check supports, tolerances and the slicer preview before printing.")
            self._show_example(event, lines=lines, local=False)
        elif capability == "export.stl":
            obj = self._practice_object()
            reports = [item for item in self._input_materials() if item.type == "report"]
            if len(reports) != 1 or Path(reports[0].uri).resolve().parent != self.store.checkpoint_dir().resolve():
                raise ValueError("Inspect this badge before exporting it")
            target = self.store.checkpoint_dir() / "exports" / ("badge-" + uuid4().hex[:12] + ".stl")
            export_stl(self._scene, obj, Path(reports[0].uri), target)
            self._save_state(stl=str(target))
            self._record(event, artifact_id=str(target))
            self.notice = str(target)
        else:
            return False
        return True
