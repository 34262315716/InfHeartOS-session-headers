"""Stable conversation identities, separate from one turn's executable duties."""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
import math


MAX_COMPANION_MEMBERS = 32
_IDENTITY_FIELDS = ("role_id", "state_id", "name", "title", "avatar", "personality", "catchphrase", "address")
_SPEAKER_FIELDS = ("kind", "name", "avatar", "role_id", "role_state_id", "agent_name", "description")


# A second seat of a hero in a fixed crew ("Hertz·2") has a state id of its own: the hero's id, this marker and
# the seat number (squad_runtime.clone_identity). It is never saved as a hero and never joins the roster.
CLONE_MARK = "#seat"


def seat_owner(state_id: str) -> str:
    """The hero a crew seat belongs to: its state id without the seat marker (unchanged for a hero itself)."""
    return str(state_id).split(CLONE_MARK, 1)[0]


def _identity(hero: dict) -> dict:
    role_id = str(hero.get("role_id", "") or "").strip()
    state_id = str(hero.get("state_id") or hero.get("role_state_id", "") or "").strip()
    if not role_id or not state_id:
        return {}
    member = {key: str(hero.get(key, "") or "")[:4000] for key in _IDENTITY_FIELDS}
    member.update(role_id=role_id[:256], state_id=state_id[:256])
    availability = hero.get("availability", "available")
    member["availability"] = availability if availability in {"available", "busy", "unavailable"} else "unavailable"
    speaker = hero.get("speaker")
    member["speaker"] = ({key: str(speaker.get(key, "") or "")[:4000] for key in _SPEAKER_FIELDS}
                         if isinstance(speaker, dict) else {})
    return member


def restored_companion_roster(value: dict, session_id: str) -> dict:
    """Reject foreign records and never restore execution or contribution fields."""
    if not isinstance(value, dict) or value.get("session_id") != session_id or value.get("schema") != 1:
        return {}
    members = value.get("members")
    if not isinstance(members, list) or len(members) > MAX_COMPANION_MEMBERS:
        return {}
    result = []
    seen = set()
    for hero in members:
        if not isinstance(hero, dict) or not (member := _identity(hero)):
            continue
        key = member["role_id"], member["state_id"]
        if key not in seen:
            result.append(member)
            seen.add(key)
    created_at = value.get("source_created_at", 0)
    if not isinstance(created_at, (int, float)) or not math.isfinite(created_at) or created_at < 0:
        created_at = 0.0
    primary = str(value.get("primary_state_id", "") or "")
    return dict(schema=1, session_id=session_id, members=result,
                primary_state_id=primary if any(member["state_id"] == primary for member in result) else "",
                source_id=str(value.get("source_id", "") or "")[:256], source_created_at=float(created_at))


def merge_companion_roster(roster: dict, heroes: Sequence[dict], *, session_id: str,
                           source_id: str = "", source_created_at: float = 0.0,
                           primary_state_id: str = "") -> dict:
    """Add identities in a stable order without importing a task's permissions."""
    result = restored_companion_roster(roster, session_id) or dict(
        schema=1, session_id=session_id, members=[], primary_state_id="", source_id="", source_created_at=0.0)
    members = result["members"]
    by_key = {(member["role_id"], member["state_id"]): index for index, member in enumerate(members)}
    for hero in heroes:
        if not isinstance(hero, dict) or not (member := _identity(hero)):
            continue
        key = member["role_id"], member["state_id"]
        if key in by_key:
            previous = members[by_key[key]]
            previous.update({key: value for key, value in member.items() if value})
        else:
            if len(members) >= MAX_COMPANION_MEMBERS:
                raise ValueError("This conversation already has 32 companions; start a new conversation for a different team")
            by_key[key] = len(members)
            members.append(member)
    try:
        candidate_time = float(source_created_at)
    except (TypeError, ValueError):
        candidate_time = 0.0
    if not math.isfinite(candidate_time) or candidate_time < 0:
        candidate_time = 0.0
    if candidate_time >= result["source_created_at"] and source_id:
        result.update(source_id=source_id, source_created_at=candidate_time)
        if any(member["state_id"] == primary_state_id for member in members):
            result["primary_state_id"] = primary_state_id
    return result


def standby_companion(member: dict, *, availability: str = "", chinese: bool = True) -> dict:
    """Presence grants no tools, reservations, work claims or automatic execution."""
    hero = deepcopy(member)
    availability = availability or str(member.get("availability", "available"))
    busy = availability == "busy"
    unavailable = availability == "unavailable"
    label = (("正在其他任务中" if chinese else "Busy with another task") if busy else
             ("暂不可用" if chinese else "Unavailable") if unavailable else ("待命" if chinese else "On standby"))
    hero.update(status="standby", turn_assigned=False, availability=availability,
                assignment="", assignment_label=label, purpose="", execution_mode="read_only",
                base_prompt="", runtime_profile="", team_assignment={}, progress="", contribution="",
                evidence=[], record_message_id="", speech={})
    return hero


def roster_with_turn(roster: dict, heroes: Sequence[dict], *, chinese: bool = True,
                     availability: dict[str, str] | None = None) -> list[dict]:
    """Project the stable order, replacing only participants with current duties."""
    current = {(str(hero.get("role_id", "")), str(hero.get("state_id", ""))): hero for hero in heroes}
    result = []
    for member in roster.get("members", ()):
        key = member["role_id"], member["state_id"]
        hero = current.pop(key, None)
        if hero is None:
            hero = standby_companion(member, availability=(availability or {}).get(member["state_id"], ""),
                                     chinese=chinese)
        result.append(deepcopy(hero))
    result.extend(deepcopy(list(current.values())))
    return result
