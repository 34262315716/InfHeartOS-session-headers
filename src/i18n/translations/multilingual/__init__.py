"""Shared source keys with independently authored Japanese and Korean text."""
from __future__ import annotations

from ..zh_hans.contexts import OPS_TCTX, PANEL_TCTX, PROP_TCTX, SEQ_OPS_TCTX, STUDIO_TCTX
from ..source_labels import ROWS as SOURCE_LABEL_ROWS
from .core import MESSAGES as CORE_MESSAGES
from .generation import MESSAGES as GENERATION_MESSAGES
from .agent import MESSAGES as AGENT_MESSAGES
from .settings import MESSAGES as SETTINGS_MESSAGES
from ..multilingual_services import MESSAGES as SERVICE_MESSAGES
from ..tripo_multiview import MULTILINGUAL_MESSAGES
from .agent_complete import ROWS as AGENT_APPROVAL_ROWS
from .backlog_complete import ROWS as BACKLOG_ROWS
from .agent_remaining import ROWS as AGENT_INTERFACE_ROWS
from .component_remaining import ROWS as COMPONENT_ROWS
from .context_complete import ROWS as CONTEXT_ROWS
from .data_labels import ROWS as DATA_LABEL_ROWS
from .editor_complete import ROWS as EDITOR_ROWS
from .gallery_complete import ROWS as GALLERY_ROWS
from .interface_remaining import ROWS as SHARED_INTERFACE_ROWS
from .panels_complete import ROWS as PANEL_ROWS
from .services_complete import ROWS as SERVICE_INTERFACE_ROWS
from .settings_complete import ROWS as SETTINGS_INTERFACE_ROWS

# A source key can appear in Blender properties, operators and the Studio UI.
# Register each authored translation at those existing display boundaries.
CONTEXTS = (None, "", "Operator", OPS_TCTX, PANEL_TCTX, PROP_TCTX, SEQ_OPS_TCTX,
            STUDIO_TCTX, "InfHeartOSModelReasoning", "BlenderAIStudioAssetArrangementTCTX")
MESSAGES = (*CORE_MESSAGES, *GENERATION_MESSAGES, *AGENT_MESSAGES, *SETTINGS_MESSAGES,
            *SERVICE_MESSAGES, *AGENT_APPROVAL_ROWS, *AGENT_INTERFACE_ROWS, *COMPONENT_ROWS,
            *EDITOR_ROWS, *GALLERY_ROWS, *SHARED_INTERFACE_ROWS, *PANEL_ROWS,
            *SERVICE_INTERFACE_ROWS, *SETTINGS_INTERFACE_ROWS, *DATA_LABEL_ROWS, *BACKLOG_ROWS,
            *CONTEXT_ROWS)
MESSAGES = (*MESSAGES, *MULTILINGUAL_MESSAGES, *SOURCE_LABEL_ROWS)


def entries(column: int) -> tuple[tuple[str, str, str | None], ...]:
    return tuple((row[0], row[column], context)
                 for row in MESSAGES
                 for context in CONTEXTS)
