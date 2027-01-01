"""Checksummed references to separately stored SAM2 model states."""
import json
from pathlib import Path

from .split_state_cache import _load, _read_ref, STATE_SCHEMA
from .state_schema import validate_paired_state_contract

PAIR_SCHEMA = 'cmmt.model_state_pair.v1'
INDEX_SCHEMA = 'cmmt.model_state_training_index.v1'
MODEL_IDS = {'sam2.1-tiny', 'sam2.1-small', 'sam2.1-base-plus', 'sam2.1-large'}


def descriptor_stamp(path):
    """Bind a preflight receipt to both state files and their sidecars."""
    path = Path(path)
    descriptor = json.loads(path.read_text())
    paths = [path]
    for role in ('source', 'target'):
        state = path.parent / descriptor[role]['path']
        paths.extend((state, Path(str(state) + '.sha256')))
    stamps = []
    for item in paths:
        if Path(str(item) + '.writer.lock').exists():
            raise ValueError('model state has active writer')
        stat = item.stat()
        stamps.extend((stat.st_size, stat.st_mtime_ns))
    return tuple(stamps)


def load_descriptor(path, raw):
    path = Path(path)
    value = json.loads(raw)
    if value.get('schema_version') != PAIR_SCHEMA:
        raise ValueError('model state pair descriptor required')
    payload = dict(schema_version='cmmt.prepared_handoff_case.v2', metadata=value['metadata'])
    for role in ('source', 'target'):
        ref = value[role]
        # References may use ../ to share Large between directions, but must stay
        # inside the configured state root, which is the descriptor's ancestor.
        root = path.parent
        state_path = (root / ref['path']).resolve()
        allowed = (root / value['state_root']).resolve()
        if not state_path.is_relative_to(allowed):
            raise ValueError('model state reference escapes state root')
        verified = _read_ref(allowed, {**ref, 'path': state_path.relative_to(allowed).as_posix()})
        state = _load(verified.read_bytes())
        if (state.get('schema_version') != STATE_SCHEMA or
                state.get('model_id') != value['metadata'][role + '_model_id'] or
                state.get('model_id') != ref['model_id'] or
                state.get('case_id') != value['case_id']):
            raise ValueError('model state identity mismatch')
        if state.get('alignment') != value['alignment']:
            raise ValueError('model state prompt/frame provenance mismatch')
        payload[role + '_canonical'] = state['canonical_state']
    validate_paired_state_contract(payload['source_canonical'], payload['target_canonical'])
    return payload
