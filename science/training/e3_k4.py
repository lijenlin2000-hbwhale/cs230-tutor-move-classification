"""E3-k4 production input encoder over authenticated chronological train/dev views."""
from __future__ import annotations

from typing import Any

from tutoring_context.canonical import Record, digest, json_bytes
from tutoring_context.e3_k2_encoding import component_ids, encode_records as encode_k2, role_ids
from tutoring_context.validation import require

BUDGET = 256
IDENTITY = ('example_id', 'assigned_split', 'label', 'label_id')


def backfill(lengths: list[int], markers: list[int], spare: int) -> list[int | None]:
    """Spend k2 slack on t-3 then t-4. None marks an omitted whole segment."""
    retained: list[int | None] = [None] * len(lengths)
    for i in reversed(range(len(lengths))):
        wrapper = markers[i] + 2
        if spare < wrapper + int(lengths[i] > 0):
            break
        count = min(lengths[i], spare - wrapper)
        retained[i] = count
        spare -= wrapper + count
    return retained


def encode_records(rows: list[Record], dialogues: list[Record], tokenizer: Any
                   ) -> tuple[list[Record], list[Record], list[Record]]:
    """Return model-ready k4 rows, audit-only differences, and reconstructed k2 rows.

    The caller authenticates the envelopes and validates all positions using
    e3_k2_data.prepare_records. These exact prepared rows feed the frozen encoder.
    """
    k2, ledgers = encode_k2(rows, tokenizer)
    markers = role_ids(tokenizer)
    by_dialogue = {dialogue['dialogue_id']: dialogue['turns'] for dialogue in dialogues}
    require(len(by_dialogue) == len(dialogues), 'Duplicate k4 dialogue')
    result, differences = [], []
    for baseline, ledger in zip(k2, ledgers, strict=True):
        did, t = ledger['dialogue_id'], ledger['target_turn_index']
        selected = by_dialogue[did][max(0, t - 4):max(0, t - 2)]
        require([turn['turn_index'] for turn in selected] == list(range(max(0, t - 4), max(0, t - 2)))
                and all(turn['turn_id'] == f"{did}:t{turn['turn_index']:04d}" and turn['role'] in markers
                        for turn in selected), 'Invalid older k4 chronology or role')
        bodies = [component_ids(tokenizer, turn['clean_text']) for turn in selected]
        roles = [markers[turn['role']] for turn in selected]
        base_ids = baseline['model_input']['input_ids']
        base_mask = baseline['target_token_mask']
        kept = backfill([len(body) for body in bodies], [len(role) for role in roles], BUDGET - len(base_ids))
        prefix, older = [], []
        for turn, marker, body, count in zip(selected, roles, bodies, kept, strict=True):
            older.append({'turn_index': turn['turn_index'], 'role': turn['role'],
                          'available_body_tokens': len(body), 'retained_body_tokens': count})
            if count is not None:
                prefix.extend(marker + body[len(body) - count:] + [2, 2])
        ids = base_ids[:1] + prefix + base_ids[1:]
        mask = base_mask[:1] + [0] * len(prefix) + base_mask[1:]
        require(len(ids) == len(mask) <= BUDGET and ids[0] == 0 and ids[-1] == 2
                and ids[1 + len(prefix):] == base_ids[1:] and mask[1 + len(prefix):] == base_mask[1:],
                'k4 changed retained k2 tokens or exceeded budget')
        identity = {key: baseline[key] for key in IDENTITY}
        result.append({**identity, 'model_input': {'input_ids': ids, 'attention_mask': [1] * len(ids)},
                       'target_token_mask': mask,
                       'audit': {**baseline['audit'], 'k2_suffix_offset': len(prefix),
                                 'older_turns_retained': sum(n is not None for n in kept)}})
        differences.append({'example_id': identity['example_id'], 'assigned_split': identity['assigned_split'],
                            'k2_tokens': len(base_ids), 'k4_tokens': len(ids), 'k2_suffix_offset': len(prefix),
                            'k2_input_ids_sha256': digest(json_bytes(base_ids)),
                            'k4_input_ids_sha256': digest(json_bytes(ids)), 'older': older})
    return result, differences, k2
