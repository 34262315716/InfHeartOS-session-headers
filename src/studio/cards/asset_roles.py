"""Pure, explicit roles for each top-level resource in a frozen asset batch."""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..gui.asset_drag_payload import asset_payload_key, iter_asset_payloads


ASSET_ROLES = (("subject", "Subject"), ("style", "Style"),
               ("constraint", "Constraint"), ("reference", "Reference"))
_ROLE_LABELS = dict(ASSET_ROLES)
_KIND_LABELS = {"image": "Image", "video": "Video", "model": "Model", "audio": "Audio", "group": "Resource group"}


@dataclass(frozen=True)
class AssetRoleBinding:
    key: tuple
    payload: object
    role: str = "reference"
    label: str = ""


def default_asset_roles(payload):
    """A Shift resource group stays one row; ordinary single cards stay as-is."""
    items = tuple(iter_asset_payloads(payload))
    if len(items) < 2 and not any(getattr(item, "group_items", ()) for item in items):
        return ()
    return tuple(AssetRoleBinding(asset_payload_key(item), item, label=getattr(item, "label", "")) for item in items)


def with_role(bindings, key, role):
    if role not in _ROLE_LABELS:
        raise ValueError("Unknown asset role")
    if not any(item.key == key for item in bindings):
        raise ValueError("The staged assets changed; choose an action again")
    return tuple(replace(item, role=role) if item.key == key else item for item in bindings)


def asset_role_labels(bindings, translate=lambda value: value):
    """Compact type labels never expose long paths in the editor row."""
    counts, result = {}, []
    for item in bindings:
        kind = getattr(item.payload, "media_kind", "")
        counts[kind] = counts.get(kind, 0) + 1
        result.append(translate(_KIND_LABELS.get(kind, "Asset")) + " " + str(counts[kind]))
    return tuple(result)


def role_summary(bindings, translate=lambda value: value):
    return " · ".join(translate(label) + " " + str(count)
                      for role, label in ASSET_ROLES
                      if (count := sum(item.role == role for item in bindings)))


def role_notes(bindings, resolve, translate=lambda value: value):
    """Resolve original identities after async copy/de-duplication has finished.

    ``resolve(payload)`` returns its actual PendingAttachment or stable ID.
    Failure is atomic: no partial instruction text is returned to the caller.
    """
    if not bindings:
        return ""
    from ..agent.attachment_references import attachment_reference_token

    lines = []
    for item in bindings:
        if item.role not in _ROLE_LABELS:
            raise ValueError("Unknown asset role")
        attachment = resolve(item.payload)
        if attachment is None:
            raise ValueError("A staged asset could not be matched to the object draft")
        lines.append(translate(_ROLE_LABELS[item.role]) + ": " + attachment_reference_token(attachment))
    return translate("Asset roles:") + "\n" + "\n".join(lines)
