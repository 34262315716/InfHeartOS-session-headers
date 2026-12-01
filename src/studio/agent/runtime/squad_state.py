"""Pure, bounded presentation of squad execution and evidence-backed outcomes.

A finished model turn is not a verified scene. Raw execution fields stay intact
for recovery; every surface consumes this projection instead. Tool evidence is
accepted only when the runtime captured its provider, run and timestamp.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math



# Words of studio/task_status.py, kept literal on the agent core boundary; the
# interface translates them (gui/task_status_text.task_state_text) in every language.
_LABELS = {
    "planning": "Planning", "working": "Working",
    "reviewing": "Reviewing", "correcting": "Correcting",
    "waiting": "Waiting for your input", "standby": "Standing by",
    "plan_delivered": "Plan delivered", "submitted": "Submitted for review",
    "verified": "Verified result", "needs_attention": "Needs attention",
    "verified_unchecked": "Done, appearance not checked", "unconfirmed": "Result not yet confirmed",
    "review_found_issues": "Issues found", "review_passed": "Checks passed",
    "replied": "Reply delivered", "observation_unavailable": "No teammate response",
    "cancelled": "Canceled", "error": "Failed",
    "interrupted": "Interrupted", "queued": "Queued",
}
_ACTIVE = frozenset({"planning", "working", "reviewing", "correcting"})
_PROGRESS = {
    "planning": ("Developing the approach and assignments", "正在梳理方案与分工"),
    "working": ("Carrying out the assigned work", "正在执行本轮分工"),
    "reviewing": ("Checking the scene against the request", "正在核对场景与任务要求"),
    "correcting": ("Addressing the reported review issues", "正在处理检查反馈的问题"),
    "waiting": ("Work continues after the required input", "收到所需信息或批准后继续"),
    "standby": ("No work assigned in this turn", "本轮暂未分配工作"),
    "plan_delivered": ("The approach is ready for the next teammate", "方案已交给后续制作成员"),
    "submitted": ("The response is ready; acceptance checks remain", "制作回复已提交，等待验收"),
    "verified": ("Recorded acceptance checks passed", "已通过记录中的明确验收检查"),
    "verified_unchecked": ("The explicit checks passed; the appearance could not be checked automatically",
                           "明确检查已通过，外观未能自动核对"),
    "needs_attention": ("Outstanding work remains to be addressed", "仍有待处理事项，详见记录"),
    "unconfirmed": ("The response ended; acceptance evidence is incomplete", "回复已结束，验收证据仍不完整"),
    "review_found_issues": ("Review identified issues for correction", "检查发现了问题，等待修正"),
    "review_passed": ("The explicit scene checks have passed", "明确的场景检查条件已通过"),
    "replied": ("The answer is available in the conversation", "本轮答复已记录在对话中"),
    "observation_unavailable": ("No usable teammate response was returned; the main task continued",
                                "伙伴未返回可用结论，主流程已继续"),
    "cancelled": ("Work stopped; existing records are preserved", "工作已停止，现有记录已保留"),
    "error": ("Execution stopped with an error; see the record", "执行遇到错误，详情见记录"),
    "interrupted": ("Execution ended before completion", "执行在完成前中断"),
    "queued": ("Waiting for this assignment to start", "等待开始本轮分工"),
}
_UNAVAILABLE = frozenset({"cancelled", "error", "interrupted"})
_FINISHED = frozenset({"completed", "incomplete", "done"})
_READ_TOOLS = frozenset({"get_objects_summary", "get_object_detail_summary", "get_scene_settings",
                         "get_animation_summary", "get_keyframes", "get_node_graph", "search_scene_entities",
                         "get_scene_entity_relations", "verify_scene_contract", "get_window_layout_json",
                         "inspect_attachment", "read_attachment", "search_attachment", "list_attachment"})


# Tools that never change the scene besides the reads above: task lists, questions,
# messages, remote generation until it is imported, and web lookups.
_NON_SCENE_TOOLS = frozenset({"todo_write", "question", "submit_plan", "send_notification", "skill_load",
                              "generate_image", "generate_video", "generate_model", "web_search", "web_fetch"})
_READ_PREFIXES = ("get_", "list_", "search_", "inspect_", "preview_", "verify_", "read_", "jump_to_")


def tool_may_change_scene(tool: str) -> bool:
    """Whether a finished call may have changed the scene, so a later check is needed."""
    return tool not in _READ_TOOLS and tool not in _NON_SCENE_TOOLS and not tool.startswith(_READ_PREFIXES)


def _json_object(raw: str) -> dict:
    decoder = json.JSONDecoder()
    text = str(raw or "")[:160000]
    attempts = 0
    for offset, character in enumerate(text):
        if character != "{":
            continue
        attempts += 1
        if attempts > 64:
            break
        try:
            parsed, _end = decoder.raw_decode(text[offset:])
        except ValueError:
            continue
        if isinstance(parsed, dict) and "criteria" in parsed and "scene" in parsed:
            return parsed
    return {}


def capture_tool_evidence(*, run_id: str, message_id: str, call_id: str, tool: str,
                          status: str, result: str, arguments: str, observed_at: float,
                          source: str, phase: str = "") -> dict:
    """Freeze actual tool data at the runtime boundary, never from model prose."""
    evidence = {"id": message_id + ":" + call_id, "run_id": run_id, "message_id": message_id,
                "tool": tool, "status": status, "summary": str(result or "")[:1600],
                "observed_at": observed_at, "source": source, "phase": phase}
    if tool != "verify_scene_contract" or source != "builtin_scene" or status != "success":
        return evidence
    payload = _json_object(result)
    try:
        request = json.loads(arguments)
    except (TypeError, ValueError):
        return evidence
    criteria = payload.get("criteria")
    expected = request.get("criteria") if isinstance(request, dict) else None
    if isinstance(expected, str):
        # The tool reads criteria sent as a string of JSON as the array (spec.validate_arguments).
        try:
            expected = json.loads(expected)
        except ValueError:
            expected = None
    if (not isinstance(criteria, list) or not 1 <= len(criteria) <= 64 or not isinstance(expected, list)
            or len(expected) != len(criteria) or not isinstance(payload.get("scene"), str)
            or not payload["scene"].strip() or payload.get("status") not in {"passed", "failed", "review_required"}):
        return evidence
    pairs = zip(expected, criteria)
    if any(not isinstance(wanted, dict) or not isinstance(actual, dict)
           or not wanted.get("id") or wanted.get("id") != actual.get("id")
           or wanted.get("type") != actual.get("type")
           or actual.get("status") not in {"passed", "failed", "review_required"}
           or "actual" not in actual or "expected" not in actual for wanted, actual in pairs):
        return evidence
    # A pass with a failed/missing/truncated criterion never becomes verified. A visual
    # criterion passes only by the runtime's own check of the screenshot (appearance_check).
    passed = (payload.get("status") == "passed" and payload.get("deterministic_passed") is True
              and payload.get("visual_review_required") is False
              and all(item["status"] == "passed" and item.get("passed") is True
                      and (item.get("type") != "visual" or _runtime_checked(item)) for item in criteria))
    appearance = payload.get("appearance_check")
    # The runtime could not check the appearance and every other criterion passed.
    unchecked = (payload.get("status") == "review_required" and payload.get("deterministic_passed") is True
                 and isinstance(appearance, dict) and appearance.get("result") == "unchecked"
                 and all(item["status"] == "passed" or item.get("type") == "visual" and item["status"] == "review_required"
                         for item in criteria))
    evidence["contract"] = {
        "scene": payload["scene"][:256], "view_layer": str(payload.get("view_layer", ""))[:256],
        "status": "passed" if passed else "failed" if any(item["status"] == "failed" for item in criteria) else "review_required",
        "appearance": ("unchecked" if unchecked else
                       "checked" if any(_runtime_checked(item) for item in criteria) else ""),
        "criteria": [{"id": item["id"], "type": item["type"], "status": item["status"],
                      "expected": deepcopy(item["expected"]), "actual": deepcopy(item["actual"]),
                      "description": str(item.get("description", ""))[:320],
                      "checked": _runtime_checked(item),
                      "target": {key: deepcopy(wanted[key]) for key in ("name", "collection", "object_type") if key in wanted}}
                     for wanted, item in zip(expected, criteria)],
    }
    return evidence


def _runtime_checked(item: dict) -> bool:
    return item.get("type") == "visual" and item.get("checked_by") == "appearance_check"


def contract_accepted(contract: dict) -> bool:
    """Every criterion passed, or all but the appearance, which the runtime could not check."""
    return contract.get("status") == "passed" or (
        contract.get("status") == "review_required" and contract.get("appearance") == "unchecked")


def _owned_evidence(items: list, run_id: str, created_at: float = 0) -> list[dict]:
    if not run_id or not isinstance(items, (list, tuple)):
        return []
    return [item for item in items[-64:] if isinstance(item, dict) and item.get("run_id") == run_id
            and item.get("source") in {"builtin_scene", "builtin_attachment", "tool_runtime"}
            and type(item.get("observed_at")) in {int, float} and math.isfinite(item["observed_at"])
            and item["observed_at"] > 0 and item["observed_at"] >= created_at
            and item.get("message_id") and item.get("tool")]


def _valid_contract(value: dict | None) -> bool:
    if (not isinstance(value, dict) or not isinstance(value.get("criteria"), list)
            or not 1 <= len(value["criteria"]) <= 64 or not value.get("scene")
            or value.get("status") not in {"passed", "failed", "review_required"}):
        return False
    return all(isinstance(item, dict) and item.get("id") and item.get("type")
               and "expected" in item and "actual" in item
               and item.get("status") in {"passed", "failed", "review_required"}
               and (value["status"] != "passed"
                    or item["status"] == "passed" and (item["type"] != "visual" or item.get("checked") is True))
               and (value.get("appearance") != "unchecked" or item["status"] == "passed"
                    or item["type"] == "visual" and item["status"] == "review_required")
               for item in value["criteria"])


def review_requires_changes(observation: dict) -> bool:
    """An explicit false keeps reviewer suggestions advisory, not blocking."""
    needs_changes = observation.get("needs_changes")
    return needs_changes is True or (needs_changes is not False and bool(observation.get("issues")))


def latest_scene_write(squad: dict, *, owned_by_hero: dict[str, list[dict]] | None = None) -> float:
    run_id = str(squad.get("run_id", ""))
    created_at = float(squad.get("created_at", 0) or 0)
    heroes = [hero for hero in squad.get("heroes", ()) if isinstance(hero, dict)][:32]
    if owned_by_hero is None:
        owned_by_hero = {str(hero.get("state_id", "")): _owned_evidence(hero.get("evidence", []), run_id, created_at)
                         for hero in heroes}
    written_at = max((float(item["observed_at"]) for hero in heroes
                      if hero.get("execution_mode") != "read_only" and hero.get("status") != "standby"
                      for item in owned_by_hero.get(str(hero.get("state_id", "")), ())
                      if tool_may_change_scene(item["tool"])), default=0.0)
    return max(written_at, float(squad.get("last_write_at", 0) or 0))


def review_evidence(squad: dict, observation: dict, *, last_write: float | None = None) -> list[dict]:
    """Resolve prior reviewer contracts as references to their original calls.

    A new contract is authoritative for the final review. A report without a
    new contract may reuse that reviewer's own actual checks from this run,
    provided no later scene write invalidated them. Model prose is not evidence.
    """
    run_id = str(squad.get("run_id", ""))
    created_at = float(squad.get("created_at", 0) or 0)
    direct = _owned_evidence(observation.get("evidence", []), run_id, created_at)
    if (observation.get("phase") not in {"review", "verify"} or observation.get("status") != "completed"
            or any(_valid_contract(item.get("contract")) for item in direct)):
        return direct
    records = squad.get("observations", {})
    if not isinstance(records, dict):
        records = {}
    reviewer_id = str(observation.get("state_id", ""))
    if not reviewer_id:
        reviewer_id = next((str(key).partition(":")[2] for key, record in records.items()
                            if record is observation), "")
    reviewer = next((hero for hero in squad.get("heroes", ()) if isinstance(hero, dict)
                     and hero.get("state_id") == reviewer_id and hero.get("purpose") == "review"
                     and hero.get("status") != "standby"), {})
    if not reviewer:
        return direct
    candidates = list(_owned_evidence(reviewer.get("evidence", []), run_id, created_at))
    for key, record in records.items():
        if (not isinstance(record, dict) or record is observation or record.get("status") != "completed"
                or record.get("run_id") != run_id
                or str(record.get("state_id") or str(key).partition(":")[2]) != reviewer_id):
            continue
        candidates.extend(_owned_evidence(record.get("evidence", []), run_id, created_at))
    references = observation.get("evidence_refs")
    allowed = {value for value in references if isinstance(value, str)} if isinstance(references, list) else None
    last_write = latest_scene_write(squad) if last_write is None else last_write
    finished_at = float(observation.get("finished_at", 0) or 0)
    seen = {item.get("id") for item in direct}
    result = list(direct)
    if len(result) >= 64:
        return result
    for item in candidates:
        identifier = item.get("id")
        if (not isinstance(identifier, str) or not identifier or identifier in seen
                or (allowed is not None and identifier not in allowed)
                or item.get("source") != "builtin_scene" or item.get("tool") != "verify_scene_contract"
                or item.get("status") != "success" or not _valid_contract(item.get("contract"))
                or not last_write <= float(item["observed_at"]) <= finished_at):
            continue
        result.append(item)
        seen.add(identifier)
        if len(result) >= 64:
            break
    return result


def _entry(status: str, chinese: bool, progress: str = "", summary: str = "",
           evidence: list[dict] | None = None, message_id: str = "", label: str = "") -> dict:
    active = status in _ACTIVE
    tone = ("success" if status in {"verified", "verified_unchecked", "review_passed"} else
            "warning" if status in {"needs_attention", "review_found_issues", "observation_unavailable", "error", "interrupted"} else
            "activity" if status in {"planning", "reviewing"} else "accent" if active else "muted")
    label = label or _LABELS.get(status, _LABELS["unconfirmed"])
    safe_evidence = deepcopy((evidence or [])[-8:])
    return {"display_status": status, "display_label": label, "display_tone": tone,
            "display_active": active, "display_progress": progress or _PROGRESS.get(status, _PROGRESS["unconfirmed"])[int(chinese)],
            "result_summary": summary, "result_evidence": safe_evidence,
            "record_message_id": message_id or (str(safe_evidence[-1].get("record_message_id") or safe_evidence[-1].get("message_id", ""))
                                                if safe_evidence else "")}


def project_squad_state(squad: dict) -> dict:
    """Return task display fields and hero fields keyed by persistent state id."""
    if squad.get("source") == "card":
        return _project_card_state(squad)
    chinese = bool(squad.get("chinese", True))
    run_id = str(squad.get("run_id", ""))
    heroes = [hero for hero in squad.get("heroes", ()) if isinstance(hero, dict)][:32]
    raw = str(squad.get("status", ""))
    phase = str(squad.get("collaboration_phase", ""))
    producers = [hero for hero in heroes if hero.get("execution_mode") != "read_only" and hero.get("status") != "standby"]
    plan_only = squad.get("interaction_mode") == "plan"
    creative = bool(producers) and not plan_only
    created_at = float(squad.get("created_at", 0) or 0)
    evidence_by_hero = {str(hero.get("state_id", "")): _owned_evidence(hero.get("evidence", []), run_id, created_at) for hero in heroes}
    evidence = [item for items in evidence_by_hero.values() for item in items]
    latest_write = latest_scene_write(squad, owned_by_hero=evidence_by_hero)
    # Acceptance is about the scene. A turn that changed nothing in it has nothing
    # to accept when the request created nothing (a chat or a question) or its
    # generated media are already in the conversation; it is a reply. A creation
    # request answered only in prose stays unconfirmed, and a squad saved before
    # requests were classified ("creation" absent) stays conservative.
    requested = squad.get("creation")
    reply_only = (creative and isinstance(requested, bool) and latest_write <= 0
                  and (not requested or bool(squad.get("outputs"))))
    produced = creative and not reply_only
    records = squad.get("observations", {})
    observations = [record for record in (records.values() if isinstance(records, dict) else ())
                    if isinstance(record, dict) and record.get("run_id") == run_id
                    and record.get("phase") in {"review", "verify"} and record.get("status") == "completed"]
    observation = max(observations, key=lambda value: float(value.get("finished_at", 0) or 0), default={})
    final_evidence = review_evidence(squad, observation, last_write=latest_write)
    # One hero who builds and checks: its own scene checks are the acceptance evidence.
    self_checked = not observation and not any(
        hero.get("purpose") == "review" and hero.get("status") != "standby" for hero in heroes)
    if self_checked:
        final_evidence = [item for item in evidence if item.get("tool") == "verify_scene_contract"]
    contracts = [item for item in final_evidence if _valid_contract(item.get("contract"))
                 and item.get("source") == "builtin_scene" and item["tool"] == "verify_scene_contract"
                 and float(item["observed_at"]) >= latest_write]
    failed_contracts = [item for item in contracts if item["contract"]["status"] == "failed"]
    passed_contracts = [item for item in contracts if contract_accepted(item["contract"])]
    observed_issues = review_requires_changes(observation)
    legacy_issues = squad.get("review_status") == "needs_attention" and not observation
    verified = bool(creative and passed_contracts and not failed_contracts and not observed_issues
                    and (observation.get("needs_changes") is False or self_checked)
                    and all(contract_accepted(item["contract"]) for item in contracts))
    # Done, but the runtime could not check how it looks; the user is not asked to act.
    appearance_unchecked = verified and any(item["contract"].get("appearance") == "unchecked"
                                            for item in passed_contracts)
    incomplete = raw == "incomplete" and squad.get("execution_status") != "completed"
    issue = bool(failed_contracts or observed_issues or legacy_issues or incomplete)
    summary = ""
    result_evidence = final_evidence or evidence
    if failed_contracts:
        count = sum(item["status"] == "failed" for entry in failed_contracts for item in entry["contract"]["criteria"])
        summary = (f"{count} 项场景检查未通过，结果需要处理。" if chinese else f"{count} scene checks failed; the result needs attention.")
    elif observed_issues:
        summary = "检查英雄报告了待处理问题，具体判断见检查记录。" if chinese else "The reviewer reported issues; see the review record for its assessment."
    elif incomplete:
        summary = "本轮还有未完成事项，结果需要处理。" if chinese else "This run still has unfinished work; the result needs attention."
    elif verified:
        count = sum(item["status"] == "passed" for entry in passed_contracts for item in entry["contract"]["criteria"])
        scenes = ", ".join(dict.fromkeys(item["contract"]["scene"] for item in passed_contracts))[:160]
        summary = (f"场景 {scenes} 的 {count} 项明确检查通过。" if chinese else f"{count} explicit checks passed in scene {scenes}.")
        if appearance_unchecked:
            summary += "外观未能自动核对。" if chinese else " The appearance could not be checked automatically."
    elif produced and (raw in _FINISHED or phase == "completed"):
        summary = "尚无足够的本轮产物与验收证据。" if chinese else "Current-run output and acceptance evidence is not sufficient."
    if raw in _UNAVAILABLE or raw in {"failed", "cancelled"}:
        task_status = "error" if raw == "failed" else raw
    elif raw in {"waiting_for_user", "waiting", "approval", "paused"}:
        task_status = "waiting"
    elif raw in _FINISHED or phase == "completed":
        task_status = ("needs_attention" if issue else
                       ("verified_unchecked" if appearance_unchecked else "verified") if verified else
                       "unconfirmed" if produced else "plan_delivered" if plan_only else "replied")
    elif phase == "correction":
        task_status = "correcting"
    elif phase in {"review", "verification"}:
        task_status = "reviewing"
    elif phase == "planning":
        task_status = "planning"
    else:
        task_status = "working" if raw in {"running", "working"} else "queued"
    projection = _entry(task_status, chinese, summary=summary, evidence=result_evidence,
                        message_id=str(observation.get("record_message_id", "")))
    # Assignments run one at a time; a queued hero waits for whoever is active.
    active_name = next((str(hero.get("name") or "") for hero in heroes
                        if str(hero.get("status", "")) in {"working", "running", "planning", "reviewing"}
                        and hero.get("name")), "")
    members: dict[str, dict] = {}
    for hero in heroes:
        identifier = str(hero.get("state_id", ""))
        execution = str(hero.get("status", ""))
        purpose = str(hero.get("purpose", ""))
        own = evidence_by_hero[identifier]
        result = ""
        if execution == "standby":
            status = "standby"
            own = []
        elif execution in _UNAVAILABLE or execution == "failed":
            status = "error" if execution == "failed" else execution
        elif execution == "observation_unavailable":
            status = "observation_unavailable"
        elif execution in {"waiting", "waiting_for_user", "approval", "paused"}:
            status = "waiting"
        elif execution in {"working", "running", "planning", "reviewing"}:
            status = "correcting" if phase == "correction" and purpose == "produce" else execution if execution in _ACTIVE else "working"
        elif plan_only and execution in _FINISHED:
            status = "plan_delivered"
        elif purpose == "review" and execution in _FINISHED:
            status = "review_found_issues" if issue else "review_passed" if verified else "unconfirmed"
            result = summary
        elif purpose == "plan" and creative and execution in _FINISHED:
            status = "plan_delivered"
            result = "已交接本轮方案；方案交付不代表场景已完成。" if chinese else "The plan was handed over; scene completion remains separate."
        elif hero.get("execution_mode") == "read_only" and execution in _FINISHED:
            status = "replied"
        elif execution in _FINISHED:
            status = ("needs_attention" if issue else
                      ("verified_unchecked" if appearance_unchecked else "verified") if verified else
                      "submitted" if raw not in _FINISHED and phase != "completed" else
                      "unconfirmed" if produced else "replied")
            result = summary
        else:
            status = "queued"
        if task_status in _UNAVAILABLE and execution not in _FINISHED and execution != "standby":
            status = task_status
        progress = (("正在处理：" if chinese else "Working on: ") + str(hero["assignment"])[:120]
                    if status == "working" and hero.get("assignment") else
                    ("正在复核修正后的结果" if chinese else "Rechecking the corrected result")
                    if status == "reviewing" and phase == "verification" else
                    ((f"等 {active_name} 完成当前阶段后开始" if chinese else
                      f"Starts after {active_name} finishes the current stage")[:160]
                     if status == "queued" and active_name and hero.get("name") != active_name else ""))
        # A hero queued behind the active teammate's stage waits for that teammate.
        behind = status == "queued" and bool(active_name) and hero.get("name") != active_name
        members[identifier] = _entry(status, chinese, progress=progress, summary=result, evidence=own,
                                     message_id="" if execution == "standby" else str(hero.get("record_message_id", "")),
                                     label="Waiting for a teammate" if behind else "")
    projection["heroes"] = members
    projection["verified"] = verified and not issue and task_status not in _UNAVAILABLE
    return projection


def _project_card_state(squad: dict) -> dict:
    """Project durable card receipts without borrowing an ordinary chat's work."""
    chinese = bool(squad.get("chinese", True))
    job_id = str(squad.get("card_job_id", ""))
    raw = str(squad.get("status", ""))
    raw_steps = squad.get("card_steps", ())
    steps = [step for step in raw_steps if isinstance(step, dict)][:128] if isinstance(raw_steps, (tuple, list)) else []
    receipt_by_step: dict[int, dict] = {}
    pending_review: set[int] = set()
    for index, step in enumerate(steps):
        key, identifier = str(step.get("execution_key", "")), str(step.get("id", ""))
        owned = bool(job_id and identifier and key.startswith(job_id + ":" + identifier + ":"))
        if (step.get("status") == "completed" and step.get("verified") is True and owned
                and isinstance(step.get("result_ids", []), (list, tuple))
                and isinstance(step.get("artifacts", []), (list, tuple))
                and (step.get("result_ids") or step.get("artifacts"))):
            output = step.get("output")
            # The gateway verifies that an image-edit candidate exists before
            # completing its step. Its pending human review is a separate
            # boundary, so that receipt cannot claim an accepted result yet.
            if (step.get("review_required") is True
                    or isinstance(output, dict) and output.get("review_required") is True):
                pending_review.add(index)
                continue
            receipt_by_step[index] = {"id": key, "source": "card_runtime", "job_id": job_id,
                                      "step_id": identifier, "execution_key": key,
                                      "tool": str(step.get("title") or step.get("card_id") or "Card"), "status": "success",
                                      "summary": "卡牌产物已验证" if chinese else "Card output verified",
                                      "result_ids": deepcopy(step.get("result_ids", []))[:32],
                                      "artifacts": deepcopy(step.get("artifacts", []))[:32]}
    blocked = raw in {"blocked", "uncertain", "partial", "incomplete"}
    all_verified = bool(steps and len(receipt_by_step) == len(steps) == len(raw_steps))
    awaiting_review = bool(pending_review and len(receipt_by_step) + len(pending_review) == len(steps) == len(raw_steps))
    if raw in _UNAVAILABLE or raw == "failed":
        status = "error" if raw == "failed" else raw
    elif blocked:
        status = "needs_attention"
    elif raw in {"approval", "waiting", "waiting_for_user", "guiding", "preparing", "paused"}:
        status = "waiting"
    elif raw in _FINISHED:
        status = "verified" if all_verified else "submitted" if awaiting_review else "unconfirmed"
    else:
        status = "working" if raw in {"running", "working"} else "queued"
    summary = (f"本次卡牌任务的 {len(steps)} 个步骤均有已验证产物。" if chinese else
               f"All {len(steps)} steps in this card task have verified outputs.") if status == "verified" else (
               f"本次卡牌任务有 {len(pending_review)} 个结果等待审阅。" if chinese else
               f"{len(pending_review)} results in this card task await review.") if status == "submitted" else (
               "本次卡牌任务尚有待处理步骤。" if chinese else "This card task has steps needing attention.") if blocked else (
               "本次卡牌结果缺少完整的步骤验收记录。" if chinese else "This card result does not have complete step verification records.") if status == "unconfirmed" else ""
    review_progress = "结果已生成，等待审阅" if chinese else "The outputs are ready and await review"
    projection = _entry(status, chinese, progress=review_progress if status == "submitted" else "",
                        summary=summary, evidence=list(receipt_by_step.values()))
    members = {}
    for hero in squad.get("heroes", ()):
        if not isinstance(hero, dict):
            continue
        identifier = str(hero.get("state_id", ""))
        execution = str(hero.get("status", ""))
        own_steps = [(index, step) for index, step in enumerate(steps)
                     if step.get("role_state_id") == identifier and step.get("role_id") == hero.get("role_id")]
        own_receipts = [receipt_by_step[index] for index, _step in own_steps if index in receipt_by_step]
        own_pending = sum(index in pending_review for index, _step in own_steps)
        own_summary = ""
        if execution == "standby":
            hero_status, own_receipts = "standby", []
        elif execution in _UNAVAILABLE or execution == "failed":
            hero_status = "error" if execution == "failed" else execution
        elif execution in {"working", "running"}:
            hero_status = "working"
        elif execution in {"waiting", "waiting_for_user", "approval", "guiding", "preparing", "paused"}:
            hero_status = "waiting"
        elif execution in {"blocked", "uncertain", "partial", "incomplete"}:
            hero_status = "needs_attention"
        elif own_steps and len(own_receipts) == len(own_steps):
            hero_status = "verified"
            own_summary = (f"负责的 {len(own_steps)} 个卡牌步骤均有已验证产物。" if chinese else
                           f"All {len(own_steps)} assigned card steps have verified outputs.")
        elif own_pending and len(own_receipts) + own_pending == len(own_steps):
            hero_status = "submitted"
            own_summary = (f"负责的卡牌步骤有 {own_pending} 个结果等待审阅。" if chinese else
                           f"{own_pending} results from the assigned card steps await review.")
        elif execution in _FINISHED:
            hero_status = "unconfirmed" if raw in _FINISHED else "submitted"
            own_summary = "负责的步骤尚未全部验证。" if chinese else "The assigned steps are not all verified."
        else:
            hero_status = "queued"
        members[identifier] = _entry(hero_status, chinese,
                                    progress=review_progress if hero_status == "submitted" and own_pending else "",
                                    summary=own_summary, evidence=own_receipts)
    projection.update(heroes=members, verified=status == "verified")
    return projection
