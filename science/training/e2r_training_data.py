"""Authenticated frozen E2R inputs: encoding only, never donor selection.

The production reader accepts the certified train/dev projection and exactly the
published v2.1 inventory. Pure validation/encoding functions also accept explicit
fabricated fixtures for tests. No mixed loader, sampler, or model is invoked.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tutoring_context import e2_data, e2r_lm as v2, e2r_lm_v21 as lm, e2r_lm_v21_audit as audit
from tutoring_context.canonical import Record, digest, json_bytes, normalize
from tutoring_context.validation import require

ROOT = lm.ROOT
AUDIT_CODE_SHA256 = '10fb3d080fb3f71d56954c5e4c39bcf5b9835b49dff3e3d03ced8393de64dc2a'
MAPPING_SHA256 = '5d7e809c4538cd87a53e6e3aa1d31c2576e8a0e3d822fb653956c77a973d6aef'
AUDIT_DIR = 'outputs/e2r-lm-v2.1-feasibility-v1'
ARTIFACT_SHA256 = {
    'donors.jsonl': '87a96073689ab0c0a4177289f4d7b1e16470bd5ed3b42ba8a8e7dda8d4c10611',
    'report.json': '74974b6a7b002ddca78167c951597b88793ead1157313586dea3807e5500d92c',
    'pools.json': '79a2dab450b2a9176e576dff58412eecd7c66369bae6b78d2ba0d068d9e3e8bc',
    'output_sha256.json': 'c917080e4b3e0ca117c1bb0f3043625198f19f9895ed4c2f9997849d6c26a22f',
}
ENCODED_SHA256 = {'train': 'fc01c6eb093551283156e0f63e49a23b9ca7874c0251bd29654a0c0c031f6bf3',
                  'dev': 'db5cc261fcd063d8058075003bb6cd03884ef8ffacbe1cc8630a67f5dac785c7'}
REQUIRED_GATES = {'complete_coverage', 'exact_exception_contract', 'exact_match_at_least_90_percent_per_split',
                  'ordinary_v2_selections_preserved', 'historical_E2_native', 'control_encoding_and_replay', 'integrity'}


@dataclass(frozen=True)
class FrozenInputs:
    records: dict[str, list[Record]] = field(repr=False)
    components: dict[str, str] = field(repr=False)
    mapping: dict[str, list[Record]] = field(repr=False)
    pools: dict[str, list[Record]] = field(repr=False)
    report: Record = field(repr=False)
    proof: Record


def authenticated_inventory(directory: Path, expected: Record) -> dict[str, bytes]:
    require({p.name for p in directory.iterdir()} == set(expected), 'Frozen audit inventory differs')
    raw = {n: audit.source.regular_file(directory / n).read_bytes() for n in expected}
    require(all(digest(raw[n]) == sha for n, sha in expected.items()), 'Frozen audit checksum mismatch')
    inventory = audit.source.strict_json(raw['output_sha256.json'])
    require(inventory == {n: sha for n, sha in expected.items() if n != 'output_sha256.json'},
            'Frozen checksum inventory differs')
    return raw


def validate_mapping(records: dict[str, list[Record]], components: dict[str, str],
                     flat: list[Record], pools: Record, report: Record,
                     *, mapping_sha256: str, legacy_sha256: str,
                     exceptions: tuple[lm.ExceptionSpec, ...]) -> dict[str, list[Record]]:
    """Validate frozen rows and invert amendment metadata; never draw candidates."""
    v2._validate(records, components)
    require(report['status'] == 'PASS' and report['scientific_feasibility_met'] is True
            and report['protocol_version'] == lm.DOMAIN
            and report['publication'] == 'verified_staging_atomic_noreplace'
            and set(report['gates']) == REQUIRED_GATES
            and all(v is True for v in report['gates'].values()), 'Unaccepted feasibility report')
    require(set(pools) == {'train', 'dev'}, 'Only train/dev donor pools are permitted')
    expected_order = [(r['example_id'], s) for s in ('train', 'dev') for r in records[s]]
    require([(r['example_id'], r['assigned_split']) for r in flat] == expected_order,
            'Frozen mapping target identity/order/coverage differs')
    mapping = {s: [r for r in flat if r['assigned_split'] == s] for s in ('train', 'dev')}
    require(v2.mapping_hash(mapping) == mapping_sha256 == report['mapping_sha256'], 'Canonical frozen mapping differs')
    inverse, seen = {'train': [], 'dev': []}, set()
    specs = {e.identity_sha256: e for e in exceptions}
    for split in ('train', 'dev'):
        pool = {d['turn_id']: d for d in pools[split]}
        require(len(pool) == len(pools[split]) and [d['turn_id'] for d in pools[split]] == sorted(pool),
                'Duplicate/unsorted donor pool')
        origins = {}
        for real in records[split]:
            a = real['audit']
            if a['context_present']:
                text = real['model_input']['learner_text']
                origins[a['learner_turn_id']] = {
                    'turn_id': a['learner_turn_id'], 'dialogue_id': a['dialogue_id'],
                    'group_id': components[a['dialogue_id']], 'turn_index': a['learner_turn_index'],
                    'text_sha256': digest(text.encode()), 'normalized_text_sha256': digest(normalize(text).encode())}
        require(set(pool) == set(origins), 'Donor origins differ from real E2 contexts')
        for tid, d in pool.items():
            require(set(d) == set(origins[tid]) | {'token_count'}
                    and all(d[k] == v for k, v in origins[tid].items())
                    and type(d['token_count']) is int and d['token_count'] > 0, 'Donor provenance differs')
        require(digest(json_bytes(pools[split])) == report['feasibility']['splits'][split]['pool_sha256'],
                'Frozen pool identity differs')
        for real, selected in zip(records[split], mapping[split], strict=True):
            a = real['audit']
            require(selected['schema_version'] == lm.DOMAIN + '-donor-v1'
                    and selected['context_present'] == a['context_present']
                    and selected['recipient_dialogue_id'] == a['dialogue_id']
                    and selected['recipient_group_id'] == components[a['dialogue_id']]
                    and selected['real_learner_turn_id'] == a['learner_turn_id']
                    and selected['real_learner_turn_index'] == a['learner_turn_index']
                    and selected['missing_reason'] == a['missing_reason'], 'Frozen recipient provenance differs')
            old = {k: copy.deepcopy(v) for k, v in selected.items() if k not in
                   ('selection_tier', 'legacy_v2_row_sha256', 'exception_reference')}
            old['schema_version'] = v2.DOMAIN + '-donor-v1'
            if a['context_present']:
                donor = selected['donor']
                require(isinstance(donor, dict) and donor['turn_id'] in pool, 'Missing/unauthorized donor')
                origin = pool[donor['turn_id']]
                require(set(donor) == set(origin) | {'retained_tokens', 'retained_sha256'}
                        and all(donor[k] == v for k, v in origin.items()), 'Frozen donor metadata differs')
                require(donor['group_id'] != selected['recipient_group_id']
                        and donor['dialogue_id'] != a['dialogue_id']
                        and donor['normalized_text_sha256'] != digest(normalize(real['model_input']['learner_text']).encode()),
                        'Frozen donor component/dialogue/text-copy exclusion failed')
                if selected['real_retained_tokens']:
                    require(donor['retained_sha256'] != selected['real_retained_sha256'], 'Retained-token copy forbidden')
                require(donor['retained_tokens'] == min(donor['token_count'], selected['learner_budget'])
                        and selected['residual_tokens'] == donor['retained_tokens'] - selected['real_retained_tokens'],
                        'Frozen donor budget differs')
                if selected['selection_tier'] == 'last_resort':
                    key = lm.identity(split, real['example_id'])
                    require(key in specs and key not in seen, 'Unexpected/duplicate exception')
                    seen.add(key); spec = specs[key]
                    require(selected['mode'] == 'last_resort' and selected['exception_reference'] == spec.reference
                            and selected['residual_tokens'] == spec.signed_gap
                            and selected['real_retained_tokens'] == spec.real_retained_tokens
                            and selected['tutor_tokens'] == spec.tutor_tokens
                            and selected['learner_budget'] == spec.learner_budget
                            and selected['tolerance'] == spec.tolerance
                            and selected['eligible_donor_count'] == spec.eligible_donors
                            and selected['matched_donor_count'] == spec.nearest_candidate_count
                            and donor['retained_tokens'] == spec.nearest_retained_tokens, 'Exception contract differs')
                    old.update(mode='unmatched', donor=None, residual_tokens=None,
                               matched_donor_count=0, candidate_sha256=None)
                else:
                    require(selected['selection_tier'] == 'v2' and selected['mode'] in ('exact', 'fallback', 'zero_budget')
                            and abs(selected['residual_tokens']) <= selected['tolerance'], 'Ordinary v2 selection differs')
            else:
                require(selected['mode'] == 'missing' and selected['donor'] is None
                        and selected['selection_tier'] == 'v2', 'Missing context was substituted')
            require(digest(json_bytes(old)) == selected['legacy_v2_row_sha256'], 'Original v2 row binding differs')
            inverse[split].append(old)
    require(seen == set(specs), 'Missing expected exception')
    require(v2.mapping_hash(inverse) == legacy_sha256, 'Full-population v2 preservation differs')
    return mapping


def load_inputs() -> FrozenInputs:
    require(audit.code_identity()[0] == AUDIT_CODE_SHA256, 'Reviewed v2.1 implementation changed')
    _, base = lm.read_config()
    records, components, proof = audit.certified_inputs(
        ROOT / 'outputs/task7b-certified-train-dev-v1/train_dev_bundle.json', lm.BUNDLE_SHA256, base)
    failure = audit.authenticate_failure()
    raw = authenticated_inventory(ROOT / AUDIT_DIR, ARTIFACT_SHA256)
    report = audit.source.strict_json(raw['report.json'])
    require(report['reviewed_code_sha256'] == AUDIT_CODE_SHA256
            and report['feasibility']['legacy_v2_feasibility'] == failure['feasibility']
            and report['source']['bundle_sha256'] == lm.BUNDLE_SHA256, 'PASS report source binding differs')
    for split, expected in ENCODED_SHA256.items():
        require(report['encoding_parity'][split]['encoded_sha256'] == expected, 'Frozen encoding reference differs')
    flat = []
    for line in raw['donors.jsonl'].splitlines(keepends=True):
        row = audit.source.strict_json(line)
        require(json_bytes(row) == line, 'Noncanonical donor mapping JSONL')
        flat.append(row)
    pools = audit.source.strict_json(raw['pools.json'])
    mapping = validate_mapping(records, components, flat, pools, report,
                               mapping_sha256=MAPPING_SHA256, legacy_sha256=lm.LEGACY_MAPPING_SHA256,
                               exceptions=lm.EXCEPTIONS)
    return FrozenInputs(records, components, mapping, pools, report, proof | {
        'kind': 'authenticated_frozen_e2r_lm_v21', 'donor_file_sha256': ARTIFACT_SHA256['donors.jsonl'],
        'mapping_sha256': MAPPING_SHA256, 'audit_report_sha256': ARTIFACT_SHA256['report.json'],
        'historical_e2': report['historical_e2'], 'donor_selection_performed': False})


def encode_inputs(inputs: FrozenInputs, tokenizer: Any, base: Record) -> tuple[dict, Record, Record]:
    """Encode only published donor IDs; no matching, candidate search or RNG."""
    records, mapping = copy.deepcopy(inputs.records), copy.deepcopy(inputs.mapping)
    initial = digest(json_bytes(records)), v2.mapping_hash(mapping), digest(json_bytes(base))
    require(initial[0] == inputs.proof['prepared_sha256'] and initial[1] == inputs.proof['mapping_sha256'],
            'Authenticated records/mapping changed before encoding')
    view, encoded, stats = lm.CachedTokenizer(tokenizer), {}, {}
    try:
        cache = {}
        def tokens(text: str) -> tuple[int, ...]:
            if text not in cache: cache[text] = v2._content(text, view)
            return cache[text]
        for split in ('train', 'dev'):
            reference, real_stats = e2_data.encode_records(records[split], view, base)
            by_id = {r['example_id']: r for r in reference}
            texts = {r['audit']['learner_turn_id']: r['model_input']['learner_text']
                     for r in records[split] if r['audit']['context_present']}
            encoded[split] = []
            for real, selected in zip(records[split], mapping[split], strict=True):
                require(real['example_id'] == selected['example_id'], 'Frozen target order differs')
                baseline = by_id[real['example_id']]
                item = {k: real[k] for k in ('example_id', 'label', 'label_id', 'assigned_split')}
                if not real['audit']['context_present']:
                    item.update(model_input=copy.deepcopy(baseline['model_input']), target_token_mask=list(baseline['target_token_mask']))
                else:
                    tutor, actual = tokens(real['model_input']['tutor_text']), tokens(real['model_input']['learner_text'])
                    rt, rl = e2_data.token_budget(len(tutor), len(actual))
                    donor = tokens(texts[selected['donor']['turn_id']])
                    nt, nl = e2_data.token_budget(len(tutor), len(donor))
                    kept = list(donor[-nl:]) if nl else []
                    require(selected['tutor_tokens'] == len(tutor) and selected['real_tokens'] == len(actual)
                            and selected['tutor_retained_tokens'] == rt == nt
                            and selected['real_retained_tokens'] == rl
                            and selected['donor']['token_count'] == len(donor)
                            and selected['donor']['retained_tokens'] == nl
                            and digest(json_bytes(kept)) == selected['donor']['retained_sha256'], 'Frozen token budget/IDs differ')
                    ids = view.build_inputs_with_special_tokens(kept, list(tutor[:nt]))
                    require(ids == [0, *kept, 2, 2, *tutor[:nt], 2], 'Native pair serialization differs')
                    item.update(model_input={'input_ids': ids, 'attention_mask': [1] * len(ids)},
                                target_token_mask=[0] * (nl + 3) + [1] * nt + [0])
                ids, mask = item['model_input']['input_ids'], item['target_token_mask']
                require(set(item['model_input']) == {'input_ids', 'attention_mask'}
                        and 0 < len(ids) <= 256 and len(mask) == len(ids) and any(mask), 'Invalid training input shape')
                require([v for v,m in zip(ids,mask,strict=True) if m] ==
                        [v for v,m in zip(baseline['model_input']['input_ids'],baseline['target_token_mask'],strict=True) if m],
                        'Tutor prefix changed')
                if not real['audit']['context_present'] or selected['learner_budget'] == 0:
                    require(item['model_input'] == baseline['model_input'] and mask == baseline['target_token_mask'],
                            'Missing/zero-budget fallback changed')
                else:
                    require(len(ids)-len(baseline['model_input']['input_ids']) == selected['residual_tokens'], 'Residual differs')
                item['audit'] = {'protocol_version': lm.DOMAIN, 'real_context': copy.deepcopy(real['audit']),
                                 'donor_mapping': copy.deepcopy(selected)}
                encoded[split].append(item)
            observed = digest(json_bytes(encoded[split]))
            require(observed == inputs.report['encoding_parity'][split]['encoded_sha256'], 'Audited control encoding differs')
            stats[split] = {'targets': len(encoded[split]), 'encoded_sha256': observed,
                            'real_E2': real_stats, 'missing_exact_parity': True, 'tutor_span_parity': True}
        require(initial == (digest(json_bytes(records)), v2.mapping_hash(mapping), digest(json_bytes(base))),
                'Encoding mutated its frozen snapshot')
        return encoded, stats, inputs.proof | {'encoded_sha256': digest(json_bytes(encoded)),
                                               'encoding_by_split': {s: stats[s]['encoded_sha256'] for s in stats},
                                               'donor_selection_performed': False}
    finally:
        view.check_unchanged()
