"""One parent activity for a durable squad task and its owned card work."""
from __future__ import annotations

from collections.abc import Iterable

from ...scene_actions.activity import Activity


def project_companion_activity(summary: dict) -> Activity:
    state = str(summary["status"])
    mapped = {"ready": "waiting_for_user", "guiding": "waiting_for_user", "paused": "waiting_for_user",
              "blocked": "waiting_for_user", "partial": "incomplete", "uncertain": "waiting_for_user"}.get(state, state)
    steps = summary.get("steps", ())
    total = max(1, int(summary.get("total", 1)))
    current = summary.get("current_step", {})
    return Activity("companion:"+summary["id"], "companion", str(summary.get("goal", "Squad task")),
        mapped, str(summary.get("error") or current.get("title", "")),
        progress=int(summary.get("completed_count", 0))/total,
        created_at=float(summary.get("created_at", 0)), finished_at=float(summary.get("finished_at", 0)),
        revision=summary["id"], target_id=summary["id"],
        can_cancel=state not in {"completed", "cancelled", "failed"},
        result_ready=state=="completed" and bool(summary.get("artifacts") or summary.get("result_ids") or current.get("result_uids")),
        source_locations=tuple(summary.get("source_locations", ())),
        generation_task_ids=tuple(dict.fromkeys((*summary.get("owned_generation_ids", ()),
            *(str(value) for step in steps for value in step.get("output", {}).get("generation_task_ids", ()))))),
        acknowledged=bool(summary.get("settlement_notified")))


def aggregate_companion_activity(records: Iterable[Activity], summaries: tuple[dict, ...],
                                  owned: dict[str, set[str]]) -> tuple[Activity, ...]:
    parents = tuple(project_companion_activity(summary) for summary in summaries)
    def child(item: Activity) -> bool:
        return ((item.kind == "action_card" and item.target_id in owned.get("cards", set()))
            or (item.kind == "generation" and item.target_id in owned.get("generation", set()))
            or (item.kind == "agent" and (item.key in owned.get("agent_keys", set())
                or item.target_id in owned.get("active_sessions", set()))))
    return (*parents, *(item for item in records if not child(item)))
