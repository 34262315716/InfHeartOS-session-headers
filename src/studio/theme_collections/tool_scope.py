"""Dedicated theme sessions expose trusted plan tools or one approved asset job."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from ..core.tripo_multiview import VIEW_PARAMETERS

if TYPE_CHECKING:
    from ..agent.sessions import Session
    from .service import ThemeCollectionService

KIND = 'theme_collection'
PLAN_TOOLS = frozenset({'submit_theme_plan', 'get_theme_collection'})
READ_TOOLS = frozenset({'list_generation_models', 'get_infheartos_capabilities', 'get_theme_collection', 'get_generation_task'})
GENERATORS = {'image': 'generate_image', 'model': 'generate_model', 'video': 'generate_video'}


def parse(raw: dict) -> dict:
    if (not isinstance(raw, dict) or raw.get('schema') != 1 or raw.get('kind') != KIND
            or raw.get('phase') not in {'plan', 'produce'}
            or not isinstance(raw.get('root'), str) or not Path(raw['root']).is_absolute()
            or not isinstance(raw.get('collection_id'), str) or not raw['collection_id']
            or type(raw.get('revision')) is not int):
        return {'kind': 'invalid'}
    if raw['phase'] == 'produce' and (not isinstance(raw.get('slot_id'), str) or not isinstance(raw.get('digest'), str)):
        return {'kind': 'invalid'}
    return raw


def names(raw: dict) -> frozenset[str]:
    value = parse(raw)
    if value['kind'] != KIND:
        return frozenset()
    return PLAN_TOOLS if value['phase'] == 'plan' else READ_TOOLS | frozenset(GENERATORS.values())


def service(raw: dict) -> ThemeCollectionService:
    value = parse(raw)
    if value['kind'] != KIND:
        raise ValueError('Invalid theme session')
    # Resolve at the theme execution boundary: assets initializes GUI services,
    # whose app imports the Agent router and this scope during registration.
    from .service import ThemeCollectionService
    from ..assets.store import AssetLibraryStore

    return ThemeCollectionService(AssetLibraryStore(Path(value['root'])))


def check(session: Session, name: str, arguments_json: str) -> str:
    raw = session.tool_scope
    if name not in names(raw):
        return 'This theme session cannot use that tool'
    try:
        args = json.loads(arguments_json)
        if not isinstance(args, dict):
            raise ValueError('Expected an argument object')
        owner = service(raw)
        if raw['phase'] == 'plan':
            if owner.get(raw['collection_id']).theme['revision'] != raw['revision']:
                raise ValueError('The theme changed; request a new plan')
        else:
            owner.get(raw['collection_id'])
            if name in GENERATORS.values():
                plan = owner.validate_slot(raw['collection_id'], raw['slot_id'], raw['digest'])
                slot = plan.slot(raw['slot_id'])
                if slot.route != 'generate' or name != GENERATORS.get(slot.kind):
                    raise ValueError('Use the production route in the confirmed asset plan')
                if raw.get('submitted_task'):
                    raise ValueError('This asset job was already submitted; inspect its task')
                current = owner.get(raw['collection_id']).theme
                if any(dep not in current['results'] for dep in slot.dependencies):
                    raise ValueError('Complete the asset dependencies first')
            if name == 'get_generation_task' and args.get('task_id') != raw.get('submitted_task'):
                raise ValueError('This session can only read its own generation task')
    except (ValueError, KeyError, StopIteration, OSError) as exc:
        return str(exc)
    return ''


def production_arguments(session: Session, name: str, arguments_json: str) -> str:
    """Use the reviewed instructions and only the collection's actual images."""
    raw = session.tool_scope
    if raw.get('kind') != KIND or name not in GENERATORS.values():
        return arguments_json
    error = check(session, name, arguments_json)
    if error:
        raise ValueError(error)
    owner = service(raw)
    plan = owner.validate_slot(raw['collection_id'], raw['slot_id'], raw['digest'])
    slot = plan.slot(raw['slot_id'])
    theme = owner.get(raw['collection_id']).theme
    snapshot = owner.store.load()
    keys = list(theme['references']) + [theme['results'][dep] for dep in slot.dependencies]
    paths = {str(owner.store.managed_path(snapshot.assets[k]).resolve()) for k in keys
             if k in snapshot.assets and not snapshot.assets[k].hidden and snapshot.assets[k].media_type.value == 'image'}
    args = json.loads(arguments_json)
    references = args.get('reference_images') or []
    inputs = [references] if isinstance(references, str) else list(references)
    if args.get('image_path'):
        inputs.append(args['image_path'])
    for _view, field in VIEW_PARAMETERS[1:]:
        if args.get(field):
            inputs.append(args[field])
    if isinstance(args.get('view_images'), dict):
        inputs.extend(args['view_images'].values())
    if any(not isinstance(path, str) or str(Path(path).resolve()) not in paths for path in inputs):
        raise ValueError('Use only image references or completed dependencies from this collection')
    if name in {'generate_image', 'generate_video'}:
        args['prompt'] = slot.prompt + '\nStyle: ' + plan.style
    return json.dumps(args, ensure_ascii=False)


def recheck_approval(session: Session | None, name: str, arguments: dict) -> None:
    if session is not None and session.__dict__.get('tool_scope', {}).get('kind') == KIND:
        production_arguments(session, name, json.dumps(arguments))
