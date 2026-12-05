"""Frozen E3 BPE composition and reconstructible private retained-token ledger."""
from __future__ import annotations

import copy
from typing import Any

from tutoring_context import e2_data
from tutoring_context.canonical import Record, digest, json_bytes
from tutoring_context.e3_k2_contract import ROLES
from tutoring_context.validation import require

SEGMENT_FIELDS = {'turn_id', 'turn_index', 'role', 'is_target', 'original_body_token_count',
                  'original_body_token_ids_sha256', 'role_token_ids', 'retained_body_span',
                  'retained_body_token_ids', 'retained_body_token_count', 'segment_sha256'}
ROW_FIELDS = {'example_id', 'assigned_split', 'dialogue_id', 'target_turn_id', 'target_turn_index',
              'h', 'segments', 'flat_input_ids_sha256', 'target_body_mask_sha256', 'row_sha256'}


def _sha(value: Any) -> str:
    return digest(json_bytes(value))


def _digest_field(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _ids(value: Any) -> None:
    require(isinstance(value, list) and all(type(i) is int and 0 <= i < 50265 for i in value),
            'E3 invalid content-token ID sequence')


def component_ids(tokenizer: Any, text: str) -> list[int]:
    """Exactly the E2 independent-component tokenizer call; empty bodies allowed."""
    require(isinstance(text, str), 'E3 component text must be a string')
    ids = tokenizer(text, add_special_tokens=False, truncation=False, padding=False,
                    return_attention_mask=False)['input_ids']
    _ids(ids)
    return list(ids)


def role_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Existing BPE literals only; neither add_tokens nor embedding resize is used."""
    e2_data.validate_tokenizer(tokenizer)
    require(len(tokenizer) == 50265 and not getattr(tokenizer, 'add_prefix_space', False),
            'E3 pinned vocabulary/prefix-space policy differs')
    result = {role: component_ids(tokenizer, text) for role, text in ROLES.items()}
    require(all(result.values()), 'E3 empty role-marker IDs')
    return result


def allocation(lengths: list[int], role_lengths: list[int]) -> list[int]:
    """Target prefix first, then newest/oldest suffix budgets; no text operation."""
    require(1 <= len(lengths) <= 3 and len(lengths) == len(role_lengths)
            and all(type(n) is int and n >= 0 for n in lengths)
            and all(type(n) is int and n > 0 for n in role_lengths) and lengths[-1] > 0,
            'E3 malformed body/role lengths')
    capacity = 256 - 2 * len(lengths) - sum(role_lengths)
    require(capacity >= 1, 'E3 reserved overhead leaves no target capacity')
    retained = [0] * len(lengths)
    retained[-1] = min(lengths[-1], capacity)
    remaining = capacity - retained[-1]
    for i in range(len(lengths) - 2, -1, -1):
        retained[i] = min(lengths[i], remaining)
        remaining -= retained[i]
    return retained


def reconstruct(ledger: Record, markers: dict[str, list[int]]) -> tuple[list[int], list[int]]:
    """Independently validate ledger structure, allocation/digests and flat masks.

    Original full-body digests are source bindings; a clipped body's omitted IDs
    cannot be recovered from this ledger alone. Production also authenticates the
    certified source and seals the complete encoder output against that authority.
    """
    require(set(ledger) == ROW_FIELDS and ledger['assigned_split'] in ('train', 'dev'),
            'E3 ledger schema/partition differs')
    t, h, did = ledger['target_turn_index'], ledger['h'], ledger['dialogue_id']
    require(type(t) is int and t >= 0 and type(h) is int and h == min(t, 2)
            and isinstance(did, str) and did
            and ledger['example_id'] == ledger['target_turn_id'] == f'{did}:t{t:04d}',
            'E3 ledger target/history identity differs')
    segments = ledger['segments']
    require(isinstance(segments, list) and len(segments) == h + 1, 'E3 dropped/extra ledger segment')
    lengths, roles = [], []
    for offset, segment in enumerate(segments):
        require(set(segment) == SEGMENT_FIELDS, 'E3 ledger segment schema differs')
        position = t - h + offset
        require(type(segment['turn_index']) is int and segment['turn_index'] == position
                and segment['turn_id'] == f'{did}:t{position:04d}'
                and type(segment['is_target']) is bool and segment['is_target'] == (position == t)
                and segment['role'] in ROLES, 'E3 ledger chronology/role differs')
        require(not segment['is_target'] or segment['role'] == 'teacher', 'E3 non-tutor target')
        _ids(segment['role_token_ids']); _ids(segment['retained_body_token_ids'])
        require(segment['role_token_ids'] == markers[segment['role']], 'E3 ledger role-marker IDs differ')
        length = segment['original_body_token_count']
        require(type(length) is int and length >= 0 and _digest_field(segment['original_body_token_ids_sha256']),
                'E3 original-body identity/count differs')
        if length == 0:
            require(segment['original_body_token_ids_sha256'] == _sha([]), 'E3 empty-body hash differs')
        require(segment['segment_sha256'] == _sha({k: v for k, v in segment.items() if k != 'segment_sha256'}),
                'E3 segment digest differs')
        lengths.append(length); roles.append(len(segment['role_token_ids']))
    retained = allocation(lengths, roles)
    flat, mask = [0], [0]
    for i, (segment, count) in enumerate(zip(segments, retained, strict=True)):
        length = lengths[i]
        span = [0, count] if segment['is_target'] else [length - count, length]
        require(type(segment['retained_body_token_count']) is int
                and segment['retained_body_token_count'] == count
                and len(segment['retained_body_token_ids']) == count
                and isinstance(segment['retained_body_span'], list)
                and all(type(v) is int for v in segment['retained_body_span'])
                and segment['retained_body_span'] == span, 'E3 retained span/budget differs')
        if length == count:
            require(_sha(segment['retained_body_token_ids']) == segment['original_body_token_ids_sha256'],
                    'E3 complete retained-body hash differs')
        flat.extend(segment['role_token_ids']); mask.extend([0] * roles[i])
        flat.extend(segment['retained_body_token_ids'])
        mask.extend([int(segment['is_target'])] * count)
        boundary = [2] if i == h else [2, 2]
        flat.extend(boundary); mask.extend([0] * len(boundary))
    require(len(flat) <= 256 and len(flat) == len(mask) and any(mask), 'E3 length/target-body mask differs')
    require(ledger['flat_input_ids_sha256'] == _sha(flat)
            and ledger['target_body_mask_sha256'] == _sha(mask)
            and ledger['row_sha256'] == _sha({k: v for k, v in ledger.items() if k != 'row_sha256'}),
            'E3 reconstructed row/input/mask digest differs')
    return flat, mask


def encode_records(rows: list[Record], tokenizer: Any) -> tuple[list[Record], list[Record]]:
    """Encode a private snapshot; emit only IDs/masks in model_input, labels outside."""
    snapshot = copy.deepcopy(rows)
    before = _sha(snapshot)
    markers = role_ids(tokenizer)
    encoded, ledgers = [], []
    for row in snapshot:
        audit, segments = row['audit'], row['model_input']['segments']
        require(segments and segments[-1]['turn_index'] == audit['target_turn_index'], 'E3 target segment missing')
        originals = [component_ids(tokenizer, s['clean_text']) for s in segments]
        retained = allocation([len(ids) for ids in originals], [len(markers[s['role']]) for s in segments])
        ledger = {**{k: row[k] for k in ('example_id', 'assigned_split')},
                  **{k: audit[k] for k in ('dialogue_id', 'target_turn_id', 'target_turn_index', 'h')},
                  'segments': []}
        flat, mask = [0], [0]
        for i, (source, ids, count) in enumerate(zip(segments, originals, retained, strict=True)):
            is_target = i == len(segments) - 1
            start, end = (0, count) if is_target else (len(ids) - count, len(ids))
            # Half-open slicing explicitly yields [] for zero retention.
            body = ids[start:end]
            segment = {**{k: source[k] for k in ('turn_id', 'turn_index', 'role')},
                       'is_target': is_target, 'original_body_token_count': len(ids),
                       'original_body_token_ids_sha256': _sha(ids),
                       'role_token_ids': list(markers[source['role']]), 'retained_body_span': [start, end],
                       'retained_body_token_ids': body, 'retained_body_token_count': count}
            segment['segment_sha256'] = _sha(segment)
            ledger['segments'].append(segment)
            flat.extend(segment['role_token_ids']); mask.extend([0] * len(segment['role_token_ids']))
            flat.extend(body); mask.extend([int(is_target)] * count)
            boundary = [2] if is_target else [2, 2]
            flat.extend(boundary); mask.extend([0] * len(boundary))
        ledger.update(flat_input_ids_sha256=_sha(flat), target_body_mask_sha256=_sha(mask))
        ledger['row_sha256'] = _sha(ledger)
        require(reconstruct(ledger, markers) == (flat, mask), 'E3 independent reconstruction failed')
        encoded.append({**{k: row[k] for k in ('example_id', 'assigned_split', 'label', 'label_id')},
                        'model_input': {'input_ids': flat, 'attention_mask': [1] * len(flat)},
                        'target_token_mask': mask, 'audit': copy.deepcopy(audit)})
        ledgers.append(ledger)
    require(_sha(snapshot) == before and rows == snapshot and len(tokenizer) == 50265,
            'E3 tokenizer mutated input records or vocabulary')
    return encoded, ledgers


def verify_encoded(row: Record, ledger: Record, markers: dict[str, list[int]]) -> None:
    """Reject extra forward fields or divergence between encoded and ledger rows."""
    flat, mask = reconstruct(ledger, markers)
    require(set(row) == {'example_id', 'assigned_split', 'label', 'label_id', 'model_input',
                         'target_token_mask', 'audit'}, 'E3 encoded record schema differs')
    require(row['example_id'] == ledger['example_id'] and row['assigned_split'] == ledger['assigned_split']
            and row['model_input'] == {'input_ids': flat, 'attention_mask': [1] * len(flat)}
            and row['target_token_mask'] == mask, 'E3 encoded inputs/identity differ from ledger')
    require(set(row['model_input']) == {'input_ids', 'attention_mask'}, 'E3 metadata in forward inputs')


def native_synthetic_checks(tokenizer: Any) -> Record:
    """Actual pinned tokenizer, fabricated inputs only; no model or performance."""
    markers = role_ids(tokenizer)
    checks = 0
    for h in range(3):
        for target_text in ('A target.', ' long' * 400):
            for empty in (False, True):
                did, t = 'synthetic-native', h
                segments = [{'turn_id': f'{did}:t{i:04d}', 'turn_index': i,
                             'role': 'teacher' if i == t or i == 0 else 'learner',
                             'clean_text': target_text if i == t else ('' if empty else ' history' * 150)}
                            for i in range(t + 1)]
                row = {'example_id': f'{did}:t{t:04d}', 'assigned_split': 'train', 'label': 'focus', 'label_id': 0,
                       'model_input': {'segments': segments},
                       'audit': {'dialogue_id': did, 'target_turn_id': f'{did}:t{t:04d}',
                                 'target_turn_index': t, 'h': h}}
                encoded, ledger = encode_records([row], tokenizer)
                verify_encoded(encoded[0], ledger[0], markers)
                require(len(ledger[0]['segments']) == h + 1, 'E3 native selected history count differs')
                padded = tokenizer.pad([encoded[0]['model_input'], {'input_ids': [0, 10, 2],
                                       'attention_mask': [1, 1, 1]}], padding=True)
                require(set(padded) == {'input_ids', 'attention_mask'}
                        and all(i == 1 for i in padded['input_ids'][1][3:])
                        and all(i == 0 for i in padded['attention_mask'][1][3:]),
                        'E3 native right-padding/model fields differ')
                checks += 1
    return {'status': 'PASS', 'fabricated_native_cases': checks, 'role_token_ids': markers,
            'role_token_lengths': {k: len(v) for k, v in markers.items()}, 'vocabulary_size': len(tokenizer),
            'model_loaded': False, 'training_or_dev_scoring': False}
