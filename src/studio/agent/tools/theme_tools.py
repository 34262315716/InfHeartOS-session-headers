"""Structured theme proposals; production continues through GenerationTools."""
from __future__ import annotations

import json
import threading
from ..mcp import MCPToolResult
from ..sessions import Session
from ...theme_collections import tool_scope
from ...theme_collections.plan import PLAN_EXAMPLE, ROUTES, KINDS, RECIPES, CAPABILITIES


VECTOR = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}
SLOT_SCHEMA = {'type': 'object', 'properties': {
    'id': {'type': 'string', 'pattern': '^[a-zA-Z0-9_-]{1,64}$'}, 'name': {'type': 'string'},
    'kind': {'type': 'string', 'enum': list(KINDS)}, 'route': {'type': 'string', 'enum': list(ROUTES)},
    'prompt': {'type': 'string'}, 'asset_id': {'type': 'string'},
    'recipe': {'type': 'string', 'enum': list(RECIPES)}, 'size': VECTOR, 'color': VECTOR,
    'capabilities': {'type': 'array', 'items': {'type': 'string', 'enum': list(CAPABILITIES)}},
    'dependencies': {'type': 'array', 'items': {'type': 'string'}}, 'sample': {'type': 'boolean'},
    'notes': {'type': 'string'}}, 'required': ['id', 'name', 'kind', 'route'], 'additionalProperties': False}
INSTANCE_SCHEMA = {'type': 'object', 'properties': {
    'id': {'type': 'string'}, 'slot_id': {'type': 'string'}, 'location': VECTOR, 'rotation': VECTOR,
    'scale': VECTOR, 'locked': {'type': 'boolean'}}, 'required': ['id', 'slot_id'], 'additionalProperties': False}
SCENE_SCHEMA = {'type': 'object', 'properties': {
    'id': {'type': 'string'}, 'name': {'type': 'string'}, 'assembly': {'type': 'boolean'},
    'instances': {'type': 'array', 'minItems': 1, 'maxItems': 128, 'items': INSTANCE_SCHEMA}},
    'required': ['id', 'name', 'instances'], 'additionalProperties': False}


class ThemeTools:
    def get_openai_tools(self, session: Session) -> list[dict]:
        return [dict(type='function', function=dict(name='get_theme_collection',
            description='Read this theme collection, existing asset references, current plan and production receipts.',
            parameters={'type': 'object', 'properties': {}, 'additionalProperties': False})),
            dict(type='function', function=dict(name='submit_theme_plan',
            description='Save the complete editable production plan. Use stable IDs. Dimensions/locations are metres, rotations radians. Routes: reuse, parametric, generate, manual. Parametric recipes: box, cylinder, fence, workbench, mechanical_arm. Mark representative sample assets. Reuse only known asset IDs. Example: ' + json.dumps(PLAN_EXAMPLE),
            parameters={'type': 'object', 'properties': {'plan': {'type': 'object',
                'properties': {'style': {'type': 'string'}, 'assumptions': {'type': 'array', 'items': {'type': 'string'}},
                    'slots': {'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': SLOT_SCHEMA}, 'scenes': {'type': 'array', 'maxItems': 12, 'items': SCENE_SCHEMA}},
                'required': ['style', 'assumptions', 'slots', 'scenes'], 'additionalProperties': False}},
                'required': ['plan'], 'additionalProperties': False}))]

    def call(self, session: Session, name: str, arguments_json: str, cancel: threading.Event, *, timeout: float | None = None) -> MCPToolResult:
        error = tool_scope.check(session, name, arguments_json)
        if error or cancel.is_set():
            return MCPToolResult(error or 'Canceled', is_error=True)
        raw = session.tool_scope
        owner = tool_scope.service(raw)
        try:
            if name == 'submit_theme_plan':
                args = json.loads(arguments_json)
                if set(args) != {'plan'}:
                    raise ValueError('Expected only plan')
                owner.propose(raw['collection_id'], args['plan'], raw['revision'])
                return MCPToolResult('Plan saved. Stop here and wait for the user to review the left theme panel.')
            collection = owner.get(raw['collection_id'])
            snapshot = owner.store.load()
            assets = [dict(id=a.id, name=a.display_name, kind=a.media_type.value, path=str(owner.store.managed_path(a)))
                for a in snapshot.assets.values() if not a.hidden and (a.id in collection.theme['references'] or collection.id in a.collection_ids)]
            return MCPToolResult(json.dumps({'collection': collection.to_dict(), 'assets': assets}, ensure_ascii=False))
        except (ValueError, TypeError, KeyError) as exc:
            return MCPToolResult(str(exc), is_error=True)
