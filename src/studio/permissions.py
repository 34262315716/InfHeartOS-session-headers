"""Deterministic permission rules and credit budgets for Agent actions.

M1 only wires generation actions into this core.  The request/rule model is
intentionally tool-agnostic so MCP and Skill actions can use the same engine in
later milestones.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4


PERMISSIONS_VERSION = 1
EXTERNAL_SESSION_ID = "builtin-mcp"
AUDIT_LIMIT = 500
# The credit ledger keeps what this many recent conversations spent.
_SESSION_LEDGER_LIMIT = 256
PLAN_EXCEEDED = "This charge would pass your usage plan's budget. Confirm it separately."
# What a usage plan set to "Ask before automatic charges" still allows; None holds nothing back.
# ``component/wallet_watcher`` sets it on the main thread each frame; checks read it on any thread.
_plan_allowance: float | None = None


def set_plan_allowance(value: float | None) -> None:
    global _plan_allowance
    _plan_allowance = value if value is None or math.isfinite(value) else None


class SecurityProfile(str, Enum):
    GUARDED = "guarded"
    BALANCED = "balanced"
    TRUSTED_PROJECT = "trusted_project"


SECURITY_PROFILES = tuple(profile.value for profile in SecurityProfile)


class PermissionEffect(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class PermissionScope(str, Enum):
    ONCE = "once"
    SESSION = "session"
    ALWAYS = "always"


class PermissionMode(str, Enum):
    """会话级权限档位(参考 Codex: 请求批准 / 帮我批准 / 完全访问)。

    档位只决定规则未命中时每个 :class:`ActionTier` 的默认处置; 已保存的
    deny / ask / allow 规则、Plan 模式的强制单次审批以及断路器都优先于档位。

    - ask: 观察类动作免审; Agent 对话里可撤销的场景操作也免审 (见
      UNDOABLE_SCENE_ACTIONS); 其余写/执行/越界都按"首次弹卡 + 会话记忆"。
      没有 OS 沙箱兜底, 所以不照搬 Codex 在 Ask 档自动放行工作区编辑。
    - auto: 工作区写与执行类(shell / Blender 内 Python / 桌面控制 / 普通
      MCP 工具)自动放行; 花积分、外发数据、破坏性 MCP 仍问人。
    - full: 从不弹卡。能放行的直接放行; 本该问人的(断路器、显式 ask 规则、
      生成额度 / 余额 / 用量计划、价格未知)直接拒绝, 原因交给模型转告用户。
      Plan 模式的强制单次审批在完全访问下也不弹卡。

    三档都由会话自己选择, 不依赖任何全局设置。
    """

    ASK = "ask"
    AUTO = "auto"
    FULL = "full"


PERMISSION_MODES = tuple(mode.value for mode in PermissionMode)
DEFAULT_PERMISSION_MODE = PermissionMode.ASK.value
FULL_ACCESS_SOURCE = f"session_mode:{PermissionMode.FULL.value}"
# Full access never stops to ask: what would need the user's confirmation is
# declined instead, and the model is told why so it can pass it on.
FULL_ACCESS_DECLINED = (
    "Full access never asks for confirmation, so this was declined instead and nothing ran. "
    "Tell the user what was declined and why; if they still want it, they can change the limit "
    "or rule that stopped it, or switch this conversation's permissions to Needs confirmation "
    "and approve it there."
)


class ActionTier(IntEnum):
    """动作按效应分级; 数值越大越需要人工介入。"""

    OBSERVE = 0
    WORKSPACE_WRITE = 1
    EXECUTE = 2
    BOUNDARY = 3


MCP_READ_ACTION = "mcp.read"
MCP_CALL_ACTION = "mcp.call"
MCP_DESTRUCTIVE_ACTION = "mcp.destructive"
ATTACHMENT_UPLOAD_ACTION = "attachment.upload"

_ACTION_TIERS: dict[str, ActionTier] = {
    "computer.observe": ActionTier.OBSERVE,
    # 内置 Blender 场景工具: 读场景/截图 (observe), 改选择/视图/工作区与
    # 起渲染 job (execute); 见 agent/tools/blender_scene/spec.py。
    "blender.inspect": ActionTier.OBSERVE,
    MCP_READ_ACTION: ActionTier.OBSERVE,
    "file.write": ActionTier.WORKSPACE_WRITE,
    "file.edit": ActionTier.WORKSPACE_WRITE,
    "shell.run": ActionTier.EXECUTE,
    "python.run": ActionTier.EXECUTE,
    "addon.reload": ActionTier.EXECUTE,
    "blender.navigate": ActionTier.EXECUTE,
    "blender.render": ActionTier.EXECUTE,
    "blender.scene.edit": ActionTier.EXECUTE,
    "blender.scene.create": ActionTier.EXECUTE,
    "computer.control": ActionTier.EXECUTE,
    # Web reads disclose their query/target to an external service, so they are
    # execute-tier egress rather than passive local observation.
    "network.search": ActionTier.EXECUTE,
    "network.fetch": ActionTier.EXECUTE,
    MCP_CALL_ACTION: ActionTier.EXECUTE,
    "generation.image": ActionTier.BOUNDARY,
    "generation.video": ActionTier.BOUNDARY,
    "generation.model": ActionTier.BOUNDARY,
    # A batch of whole 3D assets: reference images and the models made from them.
    "generation.assets": ActionTier.BOUNDARY,
    ATTACHMENT_UPLOAD_ACTION: ActionTier.BOUNDARY,
    MCP_DESTRUCTIVE_ACTION: ActionTier.BOUNDARY,
}

# Scene changes an Agent chat makes in ask mode without a card: each edit or
# creation runs as one Blender undo step the user can take back with Ctrl+Z,
# and navigation only moves the view, frame or selection. Python, shell,
# rendering to files and anything that spends credits or leaves the machine
# still ask. External MCP clients do not get this.
UNDOABLE_SCENE_ACTIONS = frozenset({"blender.scene.edit", "blender.scene.create", "blender.navigate"})

# 每个档位无需询问即可放行的最高 tier。
_MODE_CEILINGS: dict[PermissionMode, ActionTier] = {
    PermissionMode.ASK: ActionTier.OBSERVE,
    PermissionMode.AUTO: ActionTier.EXECUTE,
    PermissionMode.FULL: ActionTier.BOUNDARY,
}


def tier_for_action(action: str) -> ActionTier:
    """未登记的 action 归入 boundary(fail closed): 只有完全访问才会自动放行。"""

    return _ACTION_TIERS.get(str(action or "").strip(), ActionTier.BOUNDARY)


def mode_auto_allows(mode: PermissionMode, tier: ActionTier) -> bool:
    return tier <= _MODE_CEILINGS[mode]


def is_agent_session(session_id: str) -> bool:
    """A request from an Agent chat rather than an external MCP client."""

    return str(session_id or "").strip() not in {"", EXTERNAL_SESSION_ID}


def mode_auto_allows_request(mode: PermissionMode, action: str, session_id: str) -> bool:
    """Whether the session's mode lets this request through without a card."""

    if mode_auto_allows(mode, tier_for_action(action)):
        return True
    return (
        mode is PermissionMode.ASK
        and action in UNDOABLE_SCENE_ACTIONS
        and is_agent_session(session_id)
    )


def approval_wait_seconds(session_id: str, timeout: float) -> float:
    """How long an approval card waits for the user.

    An Agent chat's run pauses on the card until the user decides or stops
    the run, however long that takes; an external MCP client keeps ``timeout``.
    """

    return math.inf if is_agent_session(session_id) else timeout


def full_access_declined(reason: str) -> str:
    """Why a full-access request was declined rather than put to the user."""

    cause = str(reason or "").strip().rstrip(".") or "This needs the user's confirmation"
    return f"{cause}. {FULL_ACCESS_DECLINED}"


def normalize_permission_mode(value: object) -> PermissionMode:
    """任何非法/空值都回落到最严的 ask。"""

    try:
        return PermissionMode(str(value or "").strip())
    except ValueError:
        return PermissionMode.ASK


def mcp_action_for_annotations(annotations: Mapping[str, object] | None) -> str:
    """按 MCP tool annotations 给外部工具定 action。

    ``readOnlyHint`` 优先于 ``destructiveHint``(与 Codex 一致); 未显式标注
    的工具视为普通执行类, 而不是按协议默认值当作破坏性工具, 否则大多数
    不写 annotations 的服务器会在"帮我批准"下持续弹卡。
    """

    if not isinstance(annotations, Mapping):
        return MCP_CALL_ACTION
    if annotations.get("readOnlyHint") is True:
        return MCP_READ_ACTION
    if annotations.get("destructiveHint") is True:
        return MCP_DESTRUCTIVE_ACTION
    return MCP_CALL_ACTION


_SHELL_SEGMENT_SPLIT = re.compile(r"\|\||&&|[;|\n]")
_POSIX_REMOVE_COMMANDS = frozenset({"rm"})
_WINDOWS_REMOVE_COMMANDS = frozenset({"rd", "rmdir"})
_HOME_TOKENS = frozenset({"$home", "${home}", "%userprofile%"})
_DRIVE_ROOT = re.compile(r"^[A-Za-z]:$")


def is_destructive_root_removal(command: str, workspace_root: str = "") -> bool:
    """命令是否删除 ``/``、用户主目录或工作区根目录本身。

    这是审批断路器: 命中的命令在任何权限档位下都必须弹卡, 且只能允许一次。
    与 Claude Code / Codex 一样只拦最明确的一类误操作, 不试图理解整段脚本。
    """

    text = str(command or "")
    if not text.strip():
        return False
    protected = _protected_removal_targets(workspace_root)
    for segment in _SHELL_SEGMENT_SPLIT.split(text):
        if not segment.strip():
            continue
        try:
            tokens = shlex.split(segment, posix="\\" not in segment)
        except ValueError:
            tokens = segment.split()
        if _segment_removes_protected_target(tokens, protected):
            return True
    return False


def _protected_removal_targets(workspace_root: str) -> set[str]:
    targets = {"/", _resolved_path(str(Path.home()))}
    root = str(workspace_root or "").strip()
    if root:
        targets.add(_resolved_path(root))
    return targets


def _resolved_path(value: str) -> str:
    try:
        return str(Path(value).expanduser().resolve())
    except (OSError, RuntimeError):
        return value


def _segment_removes_protected_target(
    tokens: list[str],
    protected: set[str],
) -> bool:
    for index, token in enumerate(tokens):
        name = Path(token.strip("\"'")).name.lower()
        if name in _POSIX_REMOVE_COMMANDS:
            operands = [
                item for item in tokens[index + 1 :] if not item.startswith("-")
            ]
        elif name in _WINDOWS_REMOVE_COMMANDS:
            operands = [
                item for item in tokens[index + 1 :] if not item.startswith("/")
            ]
        else:
            continue
        if any(
            _normalize_removal_target(operand) in protected for operand in operands
        ):
            return True
    return False


def _normalize_removal_target(token: str) -> str:
    value = token.strip().strip("\"'")
    # `rm -rf /*` 与 `rm -rf ~/` 都视为针对目录本身。
    for _ in range(2):
        if value.endswith(("/*", "\\*")):
            value = value[:-2]
        if len(value) > 1 and value.endswith(("/", "\\")):
            value = value[:-1]
    if not value:
        return "/"
    if value.lower() in _HOME_TOKENS:
        return _resolved_path(str(Path.home()))
    if _DRIVE_ROOT.match(value):
        return "/"
    if value.startswith(("/", "~")):
        resolved = _resolved_path(value)
        # Windows 上 `/` 解析成当前盘根 (如 `E:\`), 统一回到 `/` 才能命中保护集。
        if Path(resolved).parent == Path(resolved):
            return "/"
        return resolved
    return value


class PermissionPolicyError(RuntimeError):
    pass


@dataclass(frozen=True)
class PermissionRequest:
    request_id: str
    action: str
    resource: str
    session_id: str
    # 报价与余额按原值比较: 目录价格可以是小数, Tripo 余额是两位小数
    estimated_credits: int | float | None = None
    available_credits: int | float | None = None
    uploads_local_data: bool = False
    billable: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("Permission request id is required")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("Permission action is required")
        if not isinstance(self.resource, str) or not self.resource.strip():
            raise ValueError("Permission resource is required")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("Permission session id is required")
        for name, value in (
            ("estimated_credits", self.estimated_credits),
            ("available_credits", self.available_credits),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative number")
        if not isinstance(self.uploads_local_data, bool):
            raise ValueError("uploads_local_data must be a boolean")
        if not isinstance(self.billable, bool):
            raise ValueError("billable must be a boolean")


@dataclass(frozen=True)
class PermissionRule:
    id: str
    effect: PermissionEffect
    action: str
    resource: str
    max_credits_per_request: int | float | None = None
    allow_uploads: bool = False
    billable: bool = True
    created_at: float = 0.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.id, str)
            or not self.id.strip()
            or not isinstance(self.action, str)
            or not self.action.strip()
            or not isinstance(self.resource, str)
            or not self.resource.strip()
        ):
            raise ValueError("Permission rule identity is required")
        if not isinstance(self.effect, PermissionEffect):
            raise ValueError("Permission rule effect is invalid")
        if (
            self.max_credits_per_request is not None
            and (
                isinstance(self.max_credits_per_request, bool)
                or not isinstance(self.max_credits_per_request, (int, float))
                or not math.isfinite(self.max_credits_per_request)
                or self.max_credits_per_request < 0
            )
        ):
            raise ValueError(
                "max_credits_per_request must be a non-negative number"
            )
        if self.billable and self.effect is PermissionEffect.ALLOW and (
            self.max_credits_per_request is None
        ):
            raise ValueError("Allow rules require a per-request credit maximum")
        if not isinstance(self.allow_uploads, bool):
            raise ValueError("allow_uploads must be a boolean")
        if not isinstance(self.billable, bool):
            raise ValueError("billable must be a boolean")
        if not self.billable and self.max_credits_per_request is not None:
            raise ValueError(
                "Non-billable rules cannot define a credit maximum"
            )

    def matches_target(self, request: PermissionRequest) -> bool:
        return fnmatchcase(request.action, self.action) and fnmatchcase(
            request.resource,
            self.resource,
        )

    def allows(self, request: PermissionRequest) -> bool:
        if self.effect is not PermissionEffect.ALLOW:
            return False
        if not self.matches_target(request):
            return False
        if request.uploads_local_data and not self.allow_uploads:
            return False
        if request.billable != self.billable:
            return False
        if not request.billable:
            return True
        if request.estimated_credits is None:
            return False
        if self.max_credits_per_request is None:
            return False
        if request.estimated_credits > self.max_credits_per_request:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "effect": self.effect.value,
            "action": self.action,
            "resource": self.resource,
            "max_credits_per_request": self.max_credits_per_request,
            "allow_uploads": self.allow_uploads,
            "billable": self.billable,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> "PermissionRule | None":
        if not isinstance(data, dict):
            return None
        try:
            effect = PermissionEffect(str(data.get("effect") or ""))
        except ValueError:
            return None
        action = str(data.get("action") or "").strip()
        resource = str(data.get("resource") or "").strip()
        if not action or not resource:
            return None
        maximum = data.get("max_credits_per_request")
        if maximum is not None and (
            isinstance(maximum, bool)
            or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum)
            or maximum < 0
        ):
            return None
        if "allow_uploads" in data and not isinstance(
            data["allow_uploads"],
            bool,
        ):
            return None
        if "billable" in data and not isinstance(data["billable"], bool):
            return None
        billable = _strict_bool(data.get("billable", True))
        if billable and effect is PermissionEffect.ALLOW and maximum is None:
            return None
        if not billable and maximum is not None:
            return None
        created_at = data.get("created_at")
        return cls(
            id=str(data.get("id") or uuid4().hex),
            effect=effect,
            action=action,
            resource=resource,
            max_credits_per_request=maximum,
            allow_uploads=_strict_bool(data.get("allow_uploads")),
            billable=billable,
            created_at=(
                float(created_at)
                if isinstance(created_at, (int, float))
                and not isinstance(created_at, bool)
                else 0.0
            ),
        )


@dataclass(frozen=True)
class GenerationBudgetPolicy:
    auto_approve_within_budget: bool = False
    allow_reference_uploads: bool = False
    max_credits_per_request: int | None = None
    max_credits_per_session: int | None = None
    max_credits_per_day: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.auto_approve_within_budget, bool):
            raise ValueError("auto_approve_within_budget must be a boolean")
        if not isinstance(self.allow_reference_uploads, bool):
            raise ValueError("allow_reference_uploads must be a boolean")
        for name, value in (
            ("max_credits_per_request", self.max_credits_per_request),
            ("max_credits_per_session", self.max_credits_per_session),
            ("max_credits_per_day", self.max_credits_per_day),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or null")

    @property
    def is_auto_approve_configured(self) -> bool:
        return (
            self.auto_approve_within_budget
            and self.max_credits_per_request is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto_approve_within_budget": self.auto_approve_within_budget,
            "allow_reference_uploads": self.allow_reference_uploads,
            "max_credits_per_request": self.max_credits_per_request,
            "max_credits_per_session": self.max_credits_per_session,
            "max_credits_per_day": self.max_credits_per_day,
        }

    @classmethod
    def from_dict(cls, data: object) -> "GenerationBudgetPolicy":
        source = data if isinstance(data, dict) else {}
        for name in (
            "auto_approve_within_budget",
            "allow_reference_uploads",
        ):
            if name in source and not isinstance(source[name], bool):
                raise ValueError(f"{name} must be a boolean")
        for name in (
            "max_credits_per_request",
            "max_credits_per_session",
            "max_credits_per_day",
        ):
            if (
                name in source
                and source[name] is not None
                and _optional_non_negative_int(source[name]) is None
            ):
                raise ValueError(f"{name} must be a non-negative integer or null")
        return cls(
            auto_approve_within_budget=_strict_bool(
                source.get("auto_approve_within_budget")
            ),
            allow_reference_uploads=_strict_bool(
                source.get("allow_reference_uploads")
            ),
            max_credits_per_request=_optional_non_negative_int(
                source.get("max_credits_per_request")
            ),
            max_credits_per_session=_optional_non_negative_int(
                source.get("max_credits_per_session")
            ),
            max_credits_per_day=_optional_non_negative_int(
                source.get("max_credits_per_day")
            ),
        )


# The budget of the Balanced and Trusted Project profiles; turning on automatic
# approval from a generation card fills the caps the user left unlimited with it.
DEFAULT_GENERATION_BUDGET = GenerationBudgetPolicy(
    auto_approve_within_budget=True,
    allow_reference_uploads=False,
    max_credits_per_request=5000,
    max_credits_per_session=20000,
    max_credits_per_day=50000,
)


def with_budget_auto_approve(policy: GenerationBudgetPolicy) -> GenerationBudgetPolicy:
    """Approve generation within budget without asking, reference uploads included.

    Caps the user set are kept; unlimited caps take DEFAULT_GENERATION_BUDGET's.
    """

    default = DEFAULT_GENERATION_BUDGET
    return replace(
        policy,
        auto_approve_within_budget=True,
        allow_reference_uploads=True,
        max_credits_per_request=(
            default.max_credits_per_request
            if policy.max_credits_per_request is None
            else policy.max_credits_per_request
        ),
        max_credits_per_session=(
            default.max_credits_per_session
            if policy.max_credits_per_session is None
            else policy.max_credits_per_session
        ),
        max_credits_per_day=(
            default.max_credits_per_day
            if policy.max_credits_per_day is None
            else policy.max_credits_per_day
        ),
    )


@dataclass(frozen=True)
class SecurityPolicy:
    profile: str = SecurityProfile.GUARDED.value

    def __post_init__(self) -> None:
        if self.profile not in SECURITY_PROFILES:
            raise ValueError(f"Unknown security profile: {self.profile}")

    @property
    def allows_persistent_coding_rules(self) -> bool:
        return self.profile == SecurityProfile.TRUSTED_PROJECT.value

    def to_dict(self) -> dict[str, Any]:
        return {"profile": self.profile}

    @classmethod
    def from_dict(cls, data: object) -> "SecurityPolicy":
        source = data if isinstance(data, dict) else {}
        profile = str(source.get("profile") or SecurityProfile.GUARDED.value)
        return cls(profile=profile)


@dataclass(frozen=True)
class PermissionAuditEvent:
    id: str
    timestamp: float
    action: str
    resource: str
    scope: str
    source: str
    outcome: str
    session_id: str = ""
    request_id: str = ""

    def __post_init__(self) -> None:
        for name, value in (
            ("id", self.id),
            ("action", self.action),
            ("resource", self.resource),
            ("scope", self.scope),
            ("source", self.source),
            ("outcome", self.outcome),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Audit {name} is required")
        if not isinstance(self.timestamp, (int, float)) or isinstance(
            self.timestamp, bool
        ):
            raise ValueError("Audit timestamp must be numeric")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": float(self.timestamp),
            "action": self.action,
            "resource": self.resource,
            "scope": self.scope,
            "source": self.source,
            "outcome": self.outcome,
            "session_id": self.session_id,
            "request_id": self.request_id,
        }

    @classmethod
    def from_dict(cls, data: object) -> "PermissionAuditEvent | None":
        if not isinstance(data, dict):
            return None
        try:
            return cls(
                id=str(data.get("id") or uuid4().hex),
                timestamp=float(data.get("timestamp", 0.0)),
                action=str(data.get("action") or "").strip(),
                resource=str(data.get("resource") or "").strip(),
                scope=str(data.get("scope") or "pending").strip(),
                source=str(data.get("source") or "unknown").strip(),
                outcome=str(data.get("outcome") or "unknown").strip(),
                session_id=str(data.get("session_id") or ""),
                request_id=str(data.get("request_id") or ""),
            )
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True)
class PermissionDecision:
    effect: PermissionEffect
    source: str
    reason: str = ""
    rule_id: str = ""


@dataclass(frozen=True)
class PermissionAuthorization:
    request_id: str
    scope: PermissionScope
    source: str
    reservation_id: str
    estimated_credits: int | float | None


@dataclass(frozen=True)
class PermissionUsage:
    session_credits: int
    day_credits: int
    reserved_session_credits: int
    reserved_day_credits: int


@dataclass(frozen=True)
class _Reservation:
    id: str
    request_id: str
    session_id: str
    day: str
    credits: int


def default_permissions_dir() -> Path:
    return Path.home() / ".blender_ai_studio" / "agent"


def _optional_non_negative_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _strict_bool(value: object) -> bool:
    return value if isinstance(value, bool) else False


def _escape_pattern(value: str) -> str:
    """Encode a literal fnmatch value while retaining manual wildcard rules."""

    return value.replace("[", "[[]").replace("*", "[*]").replace("?", "[?]")


def _default_permissions_data() -> dict[str, Any]:
    return {
        "version": PERMISSIONS_VERSION,
        "generation": GenerationBudgetPolicy().to_dict(),
        "security": SecurityPolicy().to_dict(),
        "rules": [],
        "audit": [],
    }


class PermissionStore:
    """Thread-safe persistent rules plus the submitted-credit day ledger."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else default_permissions_dir()
        self.permissions_path = self.data_dir / "permissions.json"
        self.ledger_path = self.data_dir / "permission_ledger.json"
        self._lock = threading.RLock()
        self._data: dict[str, Any] = _default_permissions_data()
        self.load_error = ""
        self.audit_error = ""
        self.ledger_load_error = ""
        self.reload()

    def reload(self) -> None:
        with self._lock:
            if not self.permissions_path.exists():
                self._data = _default_permissions_data()
                self.load_error = ""
                self.audit_error = ""
                try:
                    self._write_permissions_locked()
                except OSError as exc:
                    self.load_error = f"{type(exc).__name__}: {exc}"
                return
            try:
                loaded = json.loads(
                    self.permissions_path.read_text(encoding="utf-8")
                )
                if not isinstance(loaded, dict):
                    raise ValueError("Permission config must be a JSON object")
                version = loaded.get("version", PERMISSIONS_VERSION)
                if isinstance(version, bool) or version != PERMISSIONS_VERSION:
                    raise ValueError("Unsupported permission config version")
                generation = loaded.get("generation", {})
                security = loaded.get("security", {})
                rules = loaded.get("rules", [])
                audit = loaded.get("audit", [])
                if not isinstance(generation, dict):
                    raise ValueError("Permission generation config must be an object")
                if not isinstance(security, dict):
                    raise ValueError("Permission security config must be an object")
                if not isinstance(rules, list):
                    raise ValueError("Permission rules must be an array")
                if not isinstance(audit, list):
                    raise ValueError("Permission audit config must be an array")
                parsed_rules: list[dict[str, Any]] = []
                for entry in rules:
                    rule = PermissionRule.from_dict(entry)
                    if rule is None:
                        raise ValueError("Permission config contains an invalid rule")
                    parsed_rules.append(rule.to_dict())
                parsed_audit = [
                    event.to_dict()
                    for entry in audit
                    if (event := PermissionAuditEvent.from_dict(entry)) is not None
                ][-AUDIT_LIMIT:]
                self._data = {
                    "version": PERMISSIONS_VERSION,
                    "generation": GenerationBudgetPolicy.from_dict(
                        generation
                    ).to_dict(),
                    "security": SecurityPolicy.from_dict(security).to_dict(),
                    "rules": parsed_rules,
                    "audit": parsed_audit,
                }
                self.load_error = ""
                self.audit_error = ""
            except (OSError, ValueError) as exc:
                self._data = _default_permissions_data()
                self.load_error = f"{type(exc).__name__}: {exc}"

    def generation_budget(self) -> GenerationBudgetPolicy:
        with self._lock:
            return GenerationBudgetPolicy.from_dict(
                self._data.get("generation")
            )

    def set_generation_budget(self, policy: GenerationBudgetPolicy) -> None:
        with self._lock:
            previous = self._data.get("generation")
            self._data["generation"] = policy.to_dict()
            try:
                self._write_permissions_locked()
                self.load_error = ""
            except OSError:
                self._data["generation"] = previous
                raise

    def security_policy(self) -> SecurityPolicy:
        with self._lock:
            return SecurityPolicy.from_dict(self._data.get("security"))

    def set_security_profile(self, profile: str) -> SecurityPolicy:
        policy = SecurityPolicy(profile=str(profile))
        with self._lock:
            previous = self._data.get("security")
            self._data["security"] = policy.to_dict()
            try:
                self._write_permissions_locked()
                self.load_error = ""
            except OSError:
                self._data["security"] = previous
                raise
        return policy

    def apply_security_profile(self, profile: str) -> SecurityPolicy:
        policy = SecurityPolicy(profile=str(profile))
        if policy.profile == SecurityProfile.GUARDED.value:
            generation = GenerationBudgetPolicy()
        else:
            generation = DEFAULT_GENERATION_BUDGET
        with self._lock:
            previous_security = self._data.get("security")
            previous_generation = self._data.get("generation")
            self._data["security"] = policy.to_dict()
            self._data["generation"] = generation.to_dict()
            try:
                self._write_permissions_locked()
                self.load_error = ""
            except OSError:
                self._data["security"] = previous_security
                self._data["generation"] = previous_generation
                raise
        return policy

    def rules(self) -> tuple[PermissionRule, ...]:
        with self._lock:
            return tuple(
                rule
                for entry in self._data.get("rules", [])
                if (rule := PermissionRule.from_dict(entry)) is not None
            )

    def upsert_rule(self, rule: PermissionRule) -> None:
        with self._lock:
            previous = self._data.get("rules", [])
            existing = [
                entry
                for entry in previous
                if not (
                    isinstance(entry, dict)
                    and str(entry.get("effect")) == rule.effect.value
                    and str(entry.get("action")) == rule.action
                    and str(entry.get("resource")) == rule.resource
                )
            ]
            existing.append(rule.to_dict())
            self._data["rules"] = existing
            try:
                self._write_permissions_locked()
                self.load_error = ""
            except OSError:
                self._data["rules"] = previous
                raise

    def remove_rule(self, rule_id: str) -> bool:
        identifier = str(rule_id)
        with self._lock:
            previous = self._data.get("rules", [])
            kept = [
                entry
                for entry in previous
                if not (
                    isinstance(entry, dict)
                    and str(entry.get("id")) == identifier
                )
            ]
            if len(kept) == len(previous):
                return False
            self._data["rules"] = kept
            try:
                self._write_permissions_locked()
                self.load_error = ""
            except OSError:
                self._data["rules"] = previous
                raise
            return True

    def clear_rules(self) -> int:
        with self._lock:
            previous = self._data.get("rules", [])
            if not previous:
                return 0
            self._data["rules"] = []
            try:
                self._write_permissions_locked()
                self.load_error = ""
            except OSError:
                self._data["rules"] = previous
                raise
            return len(previous)

    def audit_events(self, limit: int = 100) -> tuple[PermissionAuditEvent, ...]:
        with self._lock:
            bounded = max(0, min(int(limit), AUDIT_LIMIT))
            events = tuple(
                event
                for entry in self._data.get("audit", [])
                if (event := PermissionAuditEvent.from_dict(entry)) is not None
            )
            return events[-bounded:] if bounded else ()

    def record_audit(self, event: PermissionAuditEvent) -> None:
        with self._lock:
            previous = list(self._data.get("audit", []))
            self._data["audit"] = [
                *previous,
                event.to_dict(),
            ][-AUDIT_LIMIT:]
            try:
                self._write_permissions_locked()
                self.audit_error = ""
            except OSError:
                self._data["audit"] = previous
                self.audit_error = "Unable to save permission audit event"
                raise

    def clear_audit(self) -> int:
        with self._lock:
            previous = self._data.get("audit", [])
            if not previous:
                return 0
            self._data["audit"] = []
            try:
                self._write_permissions_locked()
                self.audit_error = ""
            except OSError:
                self._data["audit"] = previous
                raise
            return len(previous)

    def reset_safe_defaults(self) -> None:
        with self._lock:
            previous_data = self._data
            previous_audit = list(self._data.get("audit", []))
            self._data = _default_permissions_data()
            self._data["audit"] = previous_audit[-AUDIT_LIMIT:]
            try:
                self._write_permissions_locked()
                self.load_error = ""
                self.audit_error = ""
            except OSError:
                self._data = previous_data
                raise

    def load_daily_usage(self) -> dict[str, int]:
        with self._lock:
            if not self.ledger_path.exists():
                self.ledger_load_error = ""
                return {}
            try:
                loaded = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("Permission ledger must be a JSON object")
                version = loaded.get("version", PERMISSIONS_VERSION)
                if isinstance(version, bool) or version != PERMISSIONS_VERSION:
                    raise ValueError("Unsupported permission ledger version")
            except (OSError, ValueError) as exc:
                self.ledger_load_error = f"{type(exc).__name__}: {exc}"
                return {}
            days = loaded.get("days", {})
            if not isinstance(days, dict):
                self.ledger_load_error = "ValueError: ledger days must be an object"
                return {}
            usage: dict[str, int] = {}
            for day, value in days.items():
                credits = _optional_non_negative_int(value)
                try:
                    parsed_day = time.strptime(str(day), "%Y-%m-%d")
                except ValueError:
                    parsed_day = None
                if (
                    not isinstance(day, str)
                    or parsed_day is None
                    or time.strftime("%Y-%m-%d", parsed_day) != day
                    or credits is None
                ):
                    self.ledger_load_error = (
                        "ValueError: permission ledger contains invalid usage"
                    )
                    return {}
                usage[day] = credits
            self.ledger_load_error = ""
            return usage

    def load_session_usage(self) -> dict[str, int]:
        """Credits each recent conversation spent, oldest first; kept across restarts."""
        with self._lock:
            try:
                loaded = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}  # A missing ledger is empty; a broken one is reported by load_daily_usage.
            sessions = loaded.get("sessions") if isinstance(loaded, dict) else None
            if not isinstance(sessions, dict):
                return {}
            return {
                str(session_id): credits
                for session_id, value in sessions.items()
                if (credits := _optional_non_negative_int(value)) is not None
            }

    def save_daily_usage(self, usage: dict[str, int], sessions: dict[str, int] | None = None) -> None:
        """Save the credits spent per day and, when given, per conversation."""
        with self._lock:
            payload: dict[str, Any] = {
                "version": PERMISSIONS_VERSION,
                "days": {
                    day: int(credits)
                    for day, credits in sorted(usage.items())
                    if credits >= 0
                },
            }
            if sessions is not None:
                payload["sessions"] = {session_id: int(credits) for session_id, credits in sessions.items()}
            self._write_json_locked(self.ledger_path, payload)

    def _write_permissions_locked(self) -> None:
        self._write_json_locked(self.permissions_path, self._data)

    def _write_json_locked(self, path: Path, data: dict[str, Any]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            try:
                os.chmod(temporary, 0o600)
            except OSError:
                pass
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


class PermissionEngine:
    """Evaluates saved grants and atomically reserves generation credits."""

    def __init__(
        self,
        store: PermissionStore | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store or PermissionStore()
        self._clock = clock
        self._lock = threading.RLock()
        self._session_rules: dict[
            str,
            dict[tuple[str, str], PermissionRule],
        ] = {}
        # Per conversation, oldest first: a conversation's cap holds across restarts.
        self._session_usage: dict[str, int] = self.store.load_session_usage()
        self._daily_usage = self.store.load_daily_usage()
        self._reservations: dict[str, _Reservation] = {}
        self._ledger_error = self.store.ledger_load_error

    def preflight(
        self,
        request: PermissionRequest,
        *,
        mode: PermissionMode | None = None,
    ) -> tuple[PermissionDecision, PermissionAuthorization | None]:
        """规则评估(deny → ask → allow)之后才轮到会话档位的默认处置。

        ``mode`` 为 None 表示调用方不接受档位放行(如 Plan 模式的强制审批)。
        完全访问从不返回 ASK: 本该问人的请求改为 DENY, 原因里写明为什么没问。
        """

        with self._lock:
            decision = self._evaluate_locked(request)
            if (
                mode is not None
                and decision.effect is PermissionEffect.ASK
                and decision.source == "user"
            ):
                decision = self._mode_decision_locked(request, mode, decision)
            if mode is PermissionMode.FULL and decision.effect is PermissionEffect.ASK:
                decision = PermissionDecision(
                    effect=PermissionEffect.DENY,
                    source=FULL_ACCESS_SOURCE,
                    reason=full_access_declined(decision.reason),
                    rule_id=decision.rule_id,
                )
            if decision.effect is not PermissionEffect.ALLOW:
                self._record_audit_locked(
                    request,
                    scope="pending",
                    source=decision.source,
                    outcome=decision.effect.value,
                )
                return decision, None
            authorization = self._reserve_locked(
                request,
                scope=PermissionScope.SESSION
                if decision.source == "session_rule"
                else PermissionScope.ALWAYS
                if decision.source == "saved_rule"
                else PermissionScope.ONCE,
                source=decision.source,
            )
            self._record_audit_locked(
                request,
                scope=authorization.scope.value,
                source=decision.source,
                outcome=PermissionEffect.ALLOW.value,
            )
            return decision, authorization

    def authorize_explicit(
        self,
        request: PermissionRequest,
        scope: PermissionScope,
        *,
        rule_resource: str | None = None,
        rule_resource_is_pattern: bool = False,
    ) -> PermissionAuthorization:
        with self._lock:
            if (
                scope is not PermissionScope.ONCE
                and request.billable
                and request.estimated_credits is None
            ):
                raise PermissionPolicyError(
                    "Unknown-cost generation can only be approved once"
                )
            if scope is not PermissionScope.ONCE:
                resource = rule_resource or request.resource
                rule = PermissionRule(
                    id=uuid4().hex,
                    effect=PermissionEffect.ALLOW,
                    action=_escape_pattern(request.action),
                    resource=(
                        resource
                        if rule_resource_is_pattern
                        else _escape_pattern(resource)
                    ),
                    max_credits_per_request=(
                        request.estimated_credits if request.billable else None
                    ),
                    allow_uploads=request.uploads_local_data,
                    billable=request.billable,
                    created_at=self._clock(),
                )
                if scope is PermissionScope.SESSION:
                    session_rules = self._session_rules.setdefault(
                        request.session_id,
                        {},
                    )
                    session_rules[(rule.action, rule.resource)] = rule
                else:
                    try:
                        self.store.upsert_rule(rule)
                    except OSError as exc:
                        raise PermissionPolicyError(
                            "Unable to save the permission rule"
                        ) from exc
            authorization = self._reserve_locked(
                request,
                scope=scope,
                source="user",
            )
            self._record_audit_locked(
                request,
                scope=scope.value,
                source="user",
                outcome=PermissionEffect.ALLOW.value,
            )
            return authorization

    def record_audit(
        self,
        request: PermissionRequest,
        *,
        scope: str,
        source: str,
        outcome: str,
    ) -> None:
        with self._lock:
            self._record_audit_locked(
                request,
                scope=scope,
                source=source,
                outcome=outcome,
            )

    def _record_audit_locked(
        self,
        request: PermissionRequest,
        *,
        scope: str,
        source: str,
        outcome: str,
    ) -> None:
        if self.store.load_error:
            return
        event = PermissionAuditEvent(
            id=uuid4().hex,
            timestamp=self._clock(),
            action=request.action,
            resource=request.resource,
            scope=str(scope),
            source=str(source),
            outcome=str(outcome),
            session_id=request.session_id,
            request_id=request.request_id,
        )
        try:
            self.store.record_audit(event)
        except OSError:
            # 审计失败不能把权限引擎从“允许/询问”变成未知状态。
            pass

    def commit(self, authorization: PermissionAuthorization) -> bool:
        with self._lock:
            reservation = self._reservations.pop(
                authorization.reservation_id,
                None,
            )
            if reservation is None:
                return False
            self._record_usage_locked(reservation, reservation.credits)
            return True

    def settle(self, authorization: PermissionAuthorization, credits: int | float) -> bool:
        """Count what a reserved batch actually submitted, at most its reservation; free the rest."""
        with self._lock:
            reservation = self._reservations.pop(authorization.reservation_id, None)
            if reservation is None:
                return False
            value = float(credits)
            spent = math.ceil(value) if math.isfinite(value) and value > 0 else 0
            self._record_usage_locked(reservation, min(reservation.credits, spent))
            return True

    def _record_usage_locked(self, reservation: _Reservation, credits: int) -> None:
        if credits <= 0:
            return
        # Re-inserted last, so the oldest conversations are dropped first.
        self._session_usage[reservation.session_id] = (
            self._session_usage.pop(reservation.session_id, 0)
            + credits
        )
        while len(self._session_usage) > _SESSION_LEDGER_LIMIT:
            del self._session_usage[next(iter(self._session_usage))]
        self._daily_usage[reservation.day] = (
            self._daily_usage.get(reservation.day, 0)
            + credits
        )
        self._prune_daily_usage_locked(reservation.day)
        self._save_ledger_locked()

    def _save_ledger_locked(self) -> None:
        try:
            self.store.save_daily_usage(self._daily_usage, self._session_usage)
            self._ledger_error = ""
        except OSError as exc:
            self._ledger_error = f"{type(exc).__name__}: {exc}"

    def release(self, authorization: PermissionAuthorization) -> bool:
        with self._lock:
            return (
                self._reservations.pop(
                    authorization.reservation_id,
                    None,
                )
                is not None
            )

    def usage(self, session_id: str) -> PermissionUsage:
        with self._lock:
            day = self._day_key(self._clock())
            return PermissionUsage(
                session_credits=self._session_usage.get(session_id, 0),
                day_credits=self._daily_usage.get(day, 0),
                reserved_session_credits=sum(
                    reservation.credits
                    for reservation in self._reservations.values()
                    if reservation.session_id == session_id
                ),
                reserved_day_credits=sum(
                    reservation.credits
                    for reservation in self._reservations.values()
                    if reservation.day == day
                ),
            )

    def session_rules(self, session_id: str) -> tuple[PermissionRule, ...]:
        """当前会话在内存中的临时授权规则(供设置 UI 展示/清理)。"""

        with self._lock:
            return tuple(self._session_rules.get(session_id, {}).values())

    def security_policy(self) -> SecurityPolicy:
        return self.store.security_policy()

    def set_security_profile(self, profile: str) -> SecurityPolicy:
        return self.store.set_security_profile(profile)

    def apply_security_profile(self, profile: str) -> SecurityPolicy:
        return self.store.apply_security_profile(profile)

    def saved_rules(self) -> tuple[PermissionRule, ...]:
        return self.store.rules()

    def remove_saved_rule(self, rule_id: str) -> bool:
        return self.store.remove_rule(rule_id)

    def clear_saved_rules(self) -> int:
        return self.store.clear_rules()

    def audit_events(self, limit: int = 100) -> tuple[PermissionAuditEvent, ...]:
        return self.store.audit_events(limit)

    def clear_audit(self) -> int:
        return self.store.clear_audit()

    def reset_safe_defaults(self) -> None:
        self.store.reset_safe_defaults()

    def clear_session(self, session_id: str) -> None:
        """The conversation was deleted: forget its grants and its spending."""
        with self._lock:
            self._session_rules.pop(session_id, None)
            if self._session_usage.pop(session_id, None) is not None:
                self._save_ledger_locked()

    def clear_sessions(self) -> None:
        """Session grants end with the Agent service; what conversations spent is kept."""
        with self._lock:
            self._session_rules.clear()

    def _evaluate_locked(self, request: PermissionRequest) -> PermissionDecision:
        session_rules = tuple(
            self._session_rules.get(request.session_id, {}).values()
        )
        persistent_rules = self.store.rules()
        matching_rules = tuple(
            rule
            for rule in (*persistent_rules, *session_rules)
            if rule.matches_target(request)
        )
        for rule in matching_rules:
            if rule.effect is PermissionEffect.DENY:
                return PermissionDecision(
                    effect=PermissionEffect.DENY,
                    source="saved_rule",
                    reason="Blocked by a saved permission rule",
                    rule_id=rule.id,
                )
        for rule in matching_rules:
            if rule.effect is PermissionEffect.ASK:
                return PermissionDecision(
                    effect=PermissionEffect.ASK,
                    source="saved_rule",
                    reason="A saved permission rule requires confirmation",
                    rule_id=rule.id,
                )

        within_budget, budget_reason = self._within_budget_locked(request)
        for rule in reversed(matching_rules):
            if rule.allows(request) and within_budget:
                source = (
                    "session_rule"
                    if rule in session_rules
                    else "saved_rule"
                )
                return PermissionDecision(
                    effect=PermissionEffect.ALLOW,
                    source=source,
                    rule_id=rule.id,
                )

        policy = self.store.generation_budget()
        if (
            request.billable
            and
            policy.is_auto_approve_configured
            and (not request.uploads_local_data or policy.allow_reference_uploads)
            and within_budget
        ):
            return PermissionDecision(
                effect=PermissionEffect.ALLOW,
                source="generation_budget",
            )
        return PermissionDecision(
            effect=PermissionEffect.ASK,
            source="user",
            reason=budget_reason,
        )

    def _mode_decision_locked(
        self,
        request: PermissionRequest,
        mode: PermissionMode,
        fallback: PermissionDecision,
    ) -> PermissionDecision:
        """档位默认处置: tier 在档位上限内且(计费请求)在额度内才放行。

        额度检查沿用生成预算: 完全访问也不会越过用户设定的积分上限; 超额或
        价格未知时其他档位问人, 完全访问由 preflight 改判为拒绝。
        """

        if not mode_auto_allows_request(mode, request.action, request.session_id):
            return fallback
        within_budget, _reason = self._within_budget_locked(request)
        if not within_budget:
            return fallback
        return PermissionDecision(
            effect=PermissionEffect.ALLOW,
            source=f"session_mode:{mode.value}",
        )

    def _within_budget_locked(
        self,
        request: PermissionRequest,
    ) -> tuple[bool, str]:
        if not request.billable:
            return True, ""
        credits = request.estimated_credits
        if self.store.load_error:
            return False, "Generation permission config is unavailable"
        if self._ledger_error:
            return False, "Generation credit ledger is unavailable"
        if credits is None:
            return False, "Generation price is unknown"
        if (
            request.available_credits is not None
            and credits > request.available_credits
        ):
            return False, "Estimated credits exceed the current balance"
        left = _plan_allowance
        if left is not None and credits > left:
            return False, PLAN_EXCEEDED
        policy = self.store.generation_budget()
        if (
            policy.max_credits_per_request is not None
            and credits > policy.max_credits_per_request
        ):
            return False, "Per-request generation budget exceeded"

        day = self._day_key(self._clock())
        reserved_session = sum(
            reservation.credits
            for reservation in self._reservations.values()
            if reservation.session_id == request.session_id
        )
        reserved_day = sum(
            reservation.credits
            for reservation in self._reservations.values()
            if reservation.day == day
        )
        if (
            policy.max_credits_per_session is not None
            and self._session_usage.get(request.session_id, 0)
            + reserved_session
            + credits
            > policy.max_credits_per_session
        ):
            return False, "Session generation budget exceeded"
        if (
            policy.max_credits_per_day is not None
            and self._daily_usage.get(day, 0) + reserved_day + credits
            > policy.max_credits_per_day
        ):
            return False, "Daily generation budget exceeded"
        return True, ""

    def _reserve_locked(
        self,
        request: PermissionRequest,
        *,
        scope: PermissionScope,
        source: str,
    ) -> PermissionAuthorization:
        reservation_id = uuid4().hex
        reservation = _Reservation(
            id=reservation_id,
            request_id=request.request_id,
            session_id=request.session_id,
            day=self._day_key(self._clock()),
            # 会话 / 每日额度账本按整数积分记账, 小数报价向上取整, 只会多记不会少记
            credits=math.ceil(request.estimated_credits or 0),
        )
        self._reservations[reservation_id] = reservation
        return PermissionAuthorization(
            request_id=request.request_id,
            scope=scope,
            source=source,
            reservation_id=reservation_id,
            estimated_credits=request.estimated_credits,
        )

    def _prune_daily_usage_locked(self, current_day: str) -> None:
        if len(self._daily_usage) <= 32:
            return
        retained = sorted(self._daily_usage)[-31:]
        self._daily_usage = {
            day: self._daily_usage[day]
            for day in retained
            if day <= current_day
        }

    @staticmethod
    def _day_key(timestamp: float) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(timestamp))


__all__ = [
    "ATTACHMENT_UPLOAD_ACTION",
    "AUDIT_LIMIT",
    "ActionTier",
    "DEFAULT_GENERATION_BUDGET",
    "DEFAULT_PERMISSION_MODE",
    "EXTERNAL_SESSION_ID",
    "FULL_ACCESS_DECLINED",
    "FULL_ACCESS_SOURCE",
    "GenerationBudgetPolicy",
    "MCP_CALL_ACTION",
    "MCP_DESTRUCTIVE_ACTION",
    "MCP_READ_ACTION",
    "PERMISSION_MODES",
    "PermissionAuthorization",
    "PermissionAuditEvent",
    "PermissionDecision",
    "PermissionEffect",
    "PermissionEngine",
    "PermissionMode",
    "PermissionPolicyError",
    "PermissionRequest",
    "PermissionRule",
    "PermissionScope",
    "PermissionStore",
    "PermissionUsage",
    "SECURITY_PROFILES",
    "SecurityPolicy",
    "SecurityProfile",
    "UNDOABLE_SCENE_ACTIONS",
    "approval_wait_seconds",
    "full_access_declined",
    "is_agent_session",
    "is_destructive_root_removal",
    "mcp_action_for_annotations",
    "mode_auto_allows",
    "mode_auto_allows_request",
    "normalize_permission_mode",
    "tier_for_action",
    "with_budget_auto_approve",
]
