"""E2 frozen-source preparation and input contract; no native loading or training.

load_e2_data uses the established combined frozen loader for integrity checks,
then projects train/dev before constructing experiment views. Historical E1 IDs
and dev gold labels require checksum-authenticated saved artifacts. Training
labels and tutor text rely on frozen canonical authority, not independent text
references. No combined dataset object crosses the returned preparation boundary.

prepare_records accepts partition-keyed lists of projected canonical targets,
contexts, cleaned dialogues, and validated E1 reference records. Exact schemas
below reject annotations/privileged fields rather than silently discarding them.
Empty clean turns retain their original positions; canonical select_contexts
selects the nearest strictly earlier nonempty learner within each dialogue.

encode_records uses an injected tokenizer, not a Hub loader. Context pairs have
manual component budgets; missing context calls the unchanged E1 encoder. Model
inputs are only input_ids/attention_mask. Tutor masks and all provenance remain
outside the forward inputs. Native pinned-tokenizer verification is still needed.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from tutoring_context import dataset, e1_data
from tutoring_context.canonical import LABELS, TAG, Record, digest, json_bytes
from tutoring_context.contexts import experiment_view, select_contexts
from tutoring_context.e1 import encode_records as encode_e1
from tutoring_context.e1_data import require_pretrained_pins
from tutoring_context.evaluation import LABEL_TO_ID
from tutoring_context.validation import require

TARGET_FIELDS = {'example_id', 'turn_id', 'turn_index', 'dialogue_id', 'label', 'assigned_split'}
TURN_FIELDS = {'turn_id', 'turn_index', 'role', 'clean_text', 'content_available'}
CONTEXT_FIELDS = {'example_id', 'learner_turn_id', 'learner_turn_index', 'context_available',
                  'missing_reason', 'adjacent', 'intervening_turns', 'history_turn_ids'}
REFERENCE_FIELDS = {'example_id', 'label', 'label_id', 'assigned_split', 'model_input'}
AUDIT_FIELDS = {'dialogue_id', 'target_turn_id', 'target_turn_index', 'learner_turn_id',
                'learner_turn_index', 'context_present', 'nonadjacent_context',
                'intervening_turns', 'missing_reason'}
EXPECTED_CONTEXT = {
    'train': {'available': 10823, 'missing': 2148, 'nonadjacent': 222},
    'dev': {'available': 2328, 'missing': 452, 'nonadjacent': 41},
}
DATA_ACCESS = {
    'mode': 'frozen_combined_integrity_then_train_dev_projection',
    'mixed_partition_loader_allowed': True,
    'real_data_source': 'tutoring_context.dataset.load_dataset',
    'real_data_status': 'implemented_pending_independent_review_and_real_validation',
    'policy_decision_date': '2026-11-12',
    'e1_reference_format': 'saved_regular_files_with_audit_member_sha256',
}


@dataclass(frozen=True)
class LoadedE2Data:
    """Real preparation result, distinct from the synthetic adapter envelope.

    Records are omitted from repr; provenance contains aggregates/hashes only.
    This container is a handoff type, not an authentication credential.
    """

    records: dict[str, list[Record]] = field(repr=False)
    provenance: Record


def read_config(path: Path = Path('configs/e2.json'), *, project_root: Path | None = None) -> Record:
    """Validate E2 policy and parity against committed, aggregate E1 provenance only."""
    root = project_root or Path(__file__).resolve().parents[2]
    try:
        config = json.loads((path if path.is_absolute() else root / path).read_bytes())
        base_raw = (root / 'configs/e1.json').read_bytes()
        audit_raw = (root / 'docs/e1_audit_summary.json').read_bytes()
        base, audit = json.loads(base_raw), json.loads(audit_raw)
        provenance = config['provenance']
        require(provenance['e1_audit_summary'] == 'docs/e1_audit_summary.json'
                and hashlib.sha256(audit_raw).hexdigest() == provenance['e1_audit_summary_sha256']
                and hashlib.sha256(base_raw).hexdigest() == provenance['e1_config_sha256']
                and provenance['e1_execution_config_sha256'] == audit['execution_config_sha256']
                and provenance['e1_implementation_commit'] == audit['git_commit'], 'E1 provenance mismatch')
        require(config['experiment'] == 'E2' and config['task'] == base['task'], 'Invalid E2 task/labels')
        expected_dataset = dict(base['dataset'], view='E2', parity_reference_view='E1')
        require(config['dataset'] == expected_dataset, 'Frozen E2 dataset binding differs')
        require(config['training'] == base['training'] == audit['training_configuration']
                and config['evaluation'] == base['evaluation']
                and config['reproducibility'] == base['reproducibility']
                and config['runtime'] == audit['runtime_configuration'], 'E1 training/evaluation/runtime parity differs')
        for key in ('model', 'tokenizer'):
            expected = dict(base[key], revision=audit['pretrained_revision'], revision_status='verified')
            if key == 'tokenizer': expected['truncation'] = False
            require(config[key] == expected, f'Invalid resolved {key} configuration')
        require_pretrained_pins(config)
        require(config['initialization'] == {'source': 'original_pretrained_base', 'allow_e1_finetuned_weights': False,
                                            'classification_head': 'native_roberta_sequence_classification'}, 'Invalid E2 initialization')
        require(config['input'] == {'fields': ['learner_text', 'tutor_text'], 'source': 'canonical_clean_turns',
                'additional_normalization': None, 'allow_future_turns': False, 'allow_label_metadata': False,
                'allow_problem_or_solution_fields': False, 'reject_annotation_markup': True,
                'retain_missing_learner_context_examples': True}, 'Invalid E2 input allowlist')
        require(config['context'] == {'policy': 'most-recent-nonempty-prior-learner-v1', 'same_dialogue_only': True,
                'strictly_prior': True, 'allow_intervening_tutor_turns': True, 'missing_text': '',
                'missing_serialization': 'exact_e1_tutor_only'}, 'Invalid frozen context policy')
        require(config['serialization'] == {'format': 'native_roberta_pair', 'order': ['learner', 'tutor'],
                'pair_template': '<s> learner </s></s> tutor </s>', 'pair_special_tokens': 4, 'single_special_tokens': 2,
                'max_length': 256, 'automatic_pair_truncation': False, 'tutor_retention': 'prefix',
                'learner_retention': 'suffix', 'tutor_priority': True, 'allow_zero_learner_budget': True,
                'new_tokens': False, 'token_type_ids': False, 'pooling': 'unchanged_first_token',
                'target_mask': 'metadata_only_tutor_content_excluding_wrappers_and_padding'}, 'Invalid E2 serialization policy')
        require(config['data_access'] == DATA_ACCESS, 'Unsupported frozen-source access policy')
        require(config['expected_context'] == EXPECTED_CONTEXT, 'Historical context expectations differ')
        execution = config['execution_requirements']
        require(execution == dict(base['execution_requirements'], training_runner_implemented=True,
                native_tokenizer_smoke_completed=False, real_data_execution_allowed=False), 'Unsupported E2 execution readiness')
        require(config['artifacts']['directory'] == 'runs/e2-mathdial-v1-seed42-dev'
                and config['artifacts']['overwrite'] is False, 'Invalid E2 output namespace')
        return config
    except (KeyError, TypeError, OSError, json.JSONDecodeError):
        raise ValueError('Missing or malformed E2 configuration') from None


def _e1_references(directory: Path, audit: Record,
                   expected_counts: Mapping[str, int]) -> tuple[dict[str, list[str]], dict[str, str], Record]:
    """Authenticate existing E1 artifacts before parsing; never derive history.

    ID serialization is verified against the actual saved bytes, not assumed.
    Prediction values/logits are not used; only authenticated dev IDs/gold labels.
    """
    raw, hashes = {}, {}
    for name in ('train_ids.json', 'dev_ids.json', 'dev_predictions.jsonl'):
        path = directory / name
        require(path.is_file() and not path.is_symlink(), 'E1 reference must be a regular file')
        expected = audit['input_member_sha256'][f"runs/{audit['run_id']}/{name}"]
        raw[name] = dataset.checked_bytes(path, expected)
        hashes[name] = digest(raw[name])
    ids = {}
    for split in ('train', 'dev'):
        values = json.loads(raw[f'{split}_ids.json'])
        require(isinstance(values, list) and all(isinstance(v, str) and bool(v.strip()) for v in values),
                'Invalid E1 identity reference')
        require(len(values) == len(set(values)) == expected_counts[split], 'Incomplete E1 identity reference')
        require(raw[f'{split}_ids.json'] == json_bytes(sorted(values)), 'Unsupported saved E1 ID serialization')
        ids[split] = values
    require(set(ids['train']).isdisjoint(ids['dev']), 'E1 reference split overlap')
    gold, dev_ids = {}, set(ids['dev'])
    for line in raw['dev_predictions.jsonl'].splitlines():
        row = json.loads(line)
        tid = row['target_id']
        require(isinstance(tid, str) and tid in dev_ids and tid not in gold
                and row['assigned_split'] == 'dev' and row['gold_label'] in LABELS,
                'Invalid E1 development gold reference')
        gold[tid] = row['gold_label']
    require(set(gold) == dev_ids, 'Incomplete E1 development gold reference')
    return ids, gold, hashes


def load_e2_data(config_path: Path = Path('configs/e2.json'), *, e1_reference_directory: Path,
                 project_root: Path | None = None) -> LoadedE2Data:
    """Load frozen authority once; return validated train/dev and aggregate proof.

    Combined reads are integrity/partition work only. Select before E1 views or
    E2 adapter preparation; never tokenize, initialize a model, write, or print.
    All failures are sanitized, including exceptions originating in the loader.
    """
    root = project_root or Path(__file__).resolve().parents[2]
    stage = 'configuration verification'
    try:
        config = read_config(config_path, project_root=root)
        binding, counts = config['dataset'], config['dataset']['expected_counts']
        stage = 'frozen authority verification'
        canonical_path = dataset.project_path(root, binding['canonical_config'])
        authority_raw = dataset.checked_bytes(canonical_path)
        authority = json.loads(authority_raw)
        for key in ('manifest', 'manifest_sha256', 'dataset_version', 'source_revision',
                    'frozen_split_sha256', 'eligible_ids_sha256'):
            require(binding[key] == authority[key], 'Frozen E2 dataset binding mismatch')
        frozen = dataset.load_dataset(canonical_path, project_root=root)
        manifest_raw = dataset.checked_bytes(dataset.project_path(root, binding['manifest']), binding['manifest_sha256'])
        require(json.loads(manifest_raw) == frozen.manifest, 'Loaded frozen authority differs')
        for key in ('dataset_version', 'source_revision', 'frozen_split_sha256', 'eligible_ids_sha256'):
            require(binding[key] == frozen.manifest[key], 'Loaded dataset binding differs')
        require(counts == {s: frozen.manifest['counts']['split_targets'][s] for s in ('train', 'dev')}
                and config['reproducibility']['seed'] == frozen.manifest['seed'], 'Frozen counts/seed differ')
        assignments_raw = dataset.checked_bytes(dataset.project_path(root, frozen.manifest['assignments']),
                                                 binding['frozen_split_sha256'])
        assignments = [json.loads(line) for line in assignments_raw.splitlines()]
        # Match complete authority structurally, without projecting sealed records.
        require(dataset.assignment_bytes(frozen.targets) == assignments_raw, 'Frozen target assignments differ')
        stage = 'E1 reference verification'
        audit = json.loads(dataset.checked_bytes(dataset.project_path(root, config['provenance']['e1_audit_summary']),
                                                 config['provenance']['e1_audit_summary_sha256']))
        ids, gold, reference_hashes = _e1_references(e1_reference_directory, audit, counts)
        stage = 'train/dev projection'
        payload = {name: {'train': [], 'dev': []} for name in ('targets', 'contexts', 'dialogues', 'e1_reference')}
        selected_assignments = [r for r in assignments if r['assigned_split'] in ('train', 'dev')]
        e1_views, e0b_views = {}, {}
        for split in ('train', 'dev'):
            targets = [t for t in frozen.targets if t['assigned_split'] == split]
            target_ids = {t['example_id'] for t in targets}
            require(len(targets) == len(target_ids) == counts[split]
                    and json_bytes(sorted(target_ids)) == json_bytes(ids[split]), 'E1/E2 identity differs')
            dids = {t['dialogue_id'] for t in targets}
            dialogues = [d for d in frozen.dialogues if d['dialogue_id'] in dids]
            require(len(dialogues) == len(dids) and all(d['assigned_split'] == split for d in dialogues),
                    'Target dialogue partition differs')
            contexts = [c for c in frozen.contexts if c['example_id'] in target_ids]
            donors = [d for d in frozen.donors if d['example_id'] in target_ids]
            own_turns = {d['dialogue_id']: {turn['turn_id'] for turn in d['turns']} for d in dialogues}
            target_dialogues = {t['example_id']: t['dialogue_id'] for t in targets}
            for context in contexts:
                allowed = own_turns[target_dialogues[context['example_id']]]
                require((context['learner_turn_id'] is None or context['learner_turn_id'] in allowed)
                        and all(tid in allowed for tid in context['history_turn_ids']),
                        'Context reference outside target dialogue')
            # Existing E1 projections see ONLY authorized targets and dialogues.
            e1_views[split] = list(experiment_view('E1', dialogues, targets, contexts, donors))
            e0b_views[split] = list(experiment_view('E0b', dialogues, targets, contexts, donors))
            payload['targets'][split] = [{k: t[k] for k in TARGET_FIELDS} for t in targets]
            payload['contexts'][split] = [copy.deepcopy(c) for c in contexts]
            payload['dialogues'][split] = [{k: copy.deepcopy(d[k]) for k in ('dialogue_id', 'assigned_split', 'turns')}
                                            for d in dialogues]
        payload['e1_reference'] = e1_data.prepare_records(e1_views, e0b_views, selected_assignments, counts)
        stage = 'adapter parity and context validation'
        prepared = prepare_records(**payload, expected_counts=counts)
        require({r['example_id']: r['label'] for r in prepared['dev']} == gold, 'E1 development labels differ')
        coverage = {s: {'available': sum(r['audit']['context_present'] for r in rows),
                        'missing': sum(not r['audit']['context_present'] for r in rows),
                        'nonadjacent': sum(r['audit']['nonadjacent_context'] for r in rows)}
                    for s, rows in prepared.items()}
        require(coverage == config['expected_context'], 'Historical context aggregates differ')
        proof = {'kind': 'frozen_mathdial_train_dev', 'validation': 'passed',
                 'policy_decision_date': '2026-11-12', 'source_revision': binding['source_revision'],
                 'canonical_config_sha256': digest(authority_raw), 'manifest_sha256': digest(manifest_raw),
                 'frozen_split_sha256': binding['frozen_split_sha256'], 'eligible_ids_sha256': binding['eligible_ids_sha256'],
                 'source_checksums': copy.deepcopy(frozen.manifest['source_checksums']),
                 'artifact_sha256': copy.deepcopy(frozen.manifest['artifact_sha256']),
                 'e1_reference_sha256': reference_hashes, 'counts': dict(counts), 'context': coverage,
                 'class_counts': {s: {label: sum(r['label'] == label for r in rows) for label in LABELS}
                                  for s, rows in prepared.items()},
                 'missing_classes': {s: [label for label in LABELS if not any(r['label'] == label for r in rows)]
                                     for s, rows in prepared.items()},
                 'prepared_sha256': digest(json_bytes(prepared)),
                 'limitations': ['Training labels and all tutor text rely on frozen canonical authority; no independent per-target E1 training label/text reference.',
                                 'Learner dialogues/context have no independent isolated historical export.']}
        return LoadedE2Data(prepared, proof)
    except Exception:
        raise ValueError(f'E2 data preparation failed during {stage}; no records returned') from None


def _schema(row: Record, fields: set[str], name: str) -> None:
    require(isinstance(row, Mapping) and set(row) == fields, f'Unexpected {name} fields; annotations/privileged metadata forbidden')


def _text(text: Any, *, empty: bool = False) -> None:
    require(isinstance(text, str) and text == text.strip() and (empty or bool(text))
            and TAG.search(text) is None, 'Invalid clean text or embedded annotation markup')


def _identity(row: Record, split: str) -> None:
    require(isinstance(row['example_id'], str) and bool(row['example_id'].strip()), 'Missing target ID')
    require(row['assigned_split'] == split, 'Wrong partition; only supplied train/dev records allowed')
    require(isinstance(row['label'], str) and row['label'] in LABELS, 'Unknown target label')


def _index(rows: list[Record], fields: set[str], name: str) -> dict[str, Record]:
    require(isinstance(rows, list), f'{name} must be a record list')
    indexed = {}
    for row in rows:
        _schema(row, fields, name)
        tid = row['example_id']
        require(isinstance(tid, str) and bool(tid.strip()) and tid not in indexed, f'Missing/duplicate {name} ID')
        indexed[tid] = row
    return indexed


def prepare_records(targets: Mapping[str, list[Record]], contexts: Mapping[str, list[Record]],
                    dialogues: Mapping[str, list[Record]], e1_reference: Mapping[str, list[Record]], *,
                    expected_counts: Mapping[str, int]) -> dict[str, list[Record]]:
    """Validate authorized projections and return fresh sorted E2 text records.

    Dialogue envelopes contain only dialogue_id/assigned_split/turns; turns keep
    canonical TURN_FIELDS. Target/context/reference schemas are the constants
    above. load_e2_data projects allowed canonical fields intentionally.
    Counts are explicit for synthetic tests; a real runner must use frozen counts
    and authenticate its train/dev-only input before calling this pure function.
    """
    for value in (targets, contexts, dialogues, e1_reference, expected_counts):
        require(isinstance(value, Mapping) and set(value) == {'train', 'dev'}, 'Only train/dev partition maps are allowed')
    seen_ids, seen_dialogues, seen_turns = set(), set(), set()
    output = {}
    for split in ('train', 'dev'):
        require(type(expected_counts[split]) is int and expected_counts[split] > 0, 'Invalid expected population')
        ts = _index(targets[split], TARGET_FIELDS, 'target')
        cs = _index(contexts[split], CONTEXT_FIELDS, 'context')
        refs = _index(e1_reference[split], REFERENCE_FIELDS, 'E1 reference')
        require(set(ts) == set(cs) == set(refs) and len(ts) == expected_counts[split], 'Incomplete/extra E1/E2 target population')
        require(seen_ids.isdisjoint(ts), 'Train/dev target overlap')
        seen_ids.update(ts)
        turns, by_dialogue = {}, {}
        require(isinstance(dialogues[split], list), 'Dialogues must be a record list')
        for dialogue in dialogues[split]:
            _schema(dialogue, {'dialogue_id', 'assigned_split', 'turns'}, 'dialogue')
            did = dialogue['dialogue_id']
            require(isinstance(did, str) and bool(did.strip()) and did not in seen_dialogues, 'Duplicate/invalid dialogue ID')
            require(dialogue['assigned_split'] == split, 'Dialogue crosses partition')
            seen_dialogues.add(did)
            by_dialogue[did] = dialogue
            require(isinstance(dialogue['turns'], list) and bool(dialogue['turns']), 'Empty/malformed dialogue')
            for position, turn in enumerate(dialogue['turns']):
                _schema(turn, TURN_FIELDS, 'turn')
                require(type(turn['turn_index']) is int and turn['turn_index'] == position, 'Missing/reordered original turn positions')
                require(turn['turn_id'] == f'{did}:t{position:04d}' and turn['turn_id'] not in seen_turns, 'Wrong/duplicate turn identity')
                require(turn['role'] in ('teacher', 'learner'), 'Unknown speaker role')
                _text(turn['clean_text'], empty=True)
                require(type(turn['content_available']) is bool and turn['content_available'] == bool(turn['clean_text']), 'Invalid turn availability')
                turns[turn['turn_id']] = (did, turn)
                seen_turns.add(turn['turn_id'])
        for tid, target in ts.items():
            _identity(target, split)
            ref = refs[tid]
            _identity(ref, split)
            require(type(ref['label_id']) is int and ref['label_id'] == LABEL_TO_ID[ref['label']], 'E1 numeric label mismatch')
            _schema(ref['model_input'], {'tutor_text'}, 'E1 input')
            _text(ref['model_input']['tutor_text'])
            require(target['turn_id'] == tid and tid in turns, 'Target turn missing or ID changed')
            did, turn = turns[tid]
            require(type(target['turn_index']) is int and target['turn_index'] == turn['turn_index']
                    and target['dialogue_id'] == did and turn['role'] == 'teacher', 'Target position/dialogue/role mismatch')
            _text(turn['clean_text'])
            require(target['label'] == ref['label'] and turn['clean_text'] == ref['model_input']['tutor_text'], 'E1/E2 label or tutor-text parity differs')
        require(set(by_dialogue) == {t['dialogue_id'] for t in ts.values()}, 'Unexpected or missing target dialogue')
        # Reuse the frozen policy; do not introduce another context-selection rule.
        expected = {c['example_id']: c for c in select_contexts(dialogues[split], targets[split])}
        output[split] = []
        for tid in sorted(ts):
            c, target = cs[tid], ts[tid]
            require(type(c['context_available']) is bool and type(c['adjacent']) is bool, 'Invalid context flags')
            for key in ('learner_turn_index', 'intervening_turns'):
                require(c[key] is None or (type(c[key]) is int and c[key] >= 0), 'Invalid context position')
            require(c == expected[tid], 'Context differs from nearest prior nonempty learner; future/cross-dialogue reference forbidden')
            tutor = turns[tid][1]['clean_text']
            learner = turns[c['learner_turn_id']][1]['clean_text'] if c['context_available'] else ''
            output[split].append({'example_id': tid, 'label': target['label'], 'label_id': LABEL_TO_ID[target['label']],
                'assigned_split': split, 'model_input': {'tutor_text': tutor, 'learner_text': learner},
                'audit': {'dialogue_id': target['dialogue_id'], 'target_turn_id': tid, 'target_turn_index': target['turn_index'],
                          'learner_turn_id': c['learner_turn_id'], 'learner_turn_index': c['learner_turn_index'],
                          'context_present': c['context_available'], 'nonadjacent_context': c['context_available'] and not c['adjacent'],
                          'intervening_turns': c['intervening_turns'], 'missing_reason': c['missing_reason']}})
    return output


def _prepared(row: Record) -> None:
    _schema(row, REFERENCE_FIELDS | {'audit'}, 'prepared record')
    require(row['assigned_split'] in ('train', 'dev'), 'Research test is sealed')
    _identity(row, row['assigned_split'])
    require(type(row['label_id']) is int and row['label_id'] == LABEL_TO_ID[row['label']], 'Numeric label mismatch')
    _schema(row['model_input'], {'tutor_text', 'learner_text'}, 'E2 input')
    _text(row['model_input']['tutor_text'])
    _text(row['model_input']['learner_text'], empty=True)
    a = row['audit']
    _schema(a, AUDIT_FIELDS, 'context provenance')
    require(type(a['target_turn_index']) is int and a['target_turn_index'] >= 0
            and isinstance(a['dialogue_id'], str) and bool(a['dialogue_id'])
            and a['target_turn_id'] == row['example_id'] == f"{a['dialogue_id']}:t{a['target_turn_index']:04d}", 'Invalid target provenance')
    require(type(a['context_present']) is bool and type(a['nonadjacent_context']) is bool
            and a['context_present'] == bool(row['model_input']['learner_text']), 'Inconsistent context availability')
    if a['context_present']:
        index = a['learner_turn_index']
        require(type(index) is int and 0 <= index < a['target_turn_index']
                and a['learner_turn_id'] == f"{a['dialogue_id']}:t{index:04d}"
                and type(a['intervening_turns']) is int and a['intervening_turns'] == a['target_turn_index'] - index - 1
                and a['nonadjacent_context'] == (a['intervening_turns'] > 0) and a['missing_reason'] is None, 'Invalid prior learner provenance')
    else:
        require(a['learner_turn_id'] is a['learner_turn_index'] is a['intervening_turns'] is None
                and a['nonadjacent_context'] is False and a['missing_reason'] == 'no_prior_nonempty_learner', 'Invalid missing-context provenance')


def validate_tokenizer(tokenizer: Any) -> None:
    """Check supplied native construction at runtime; doubles do not verify HF itself."""
    require(tokenizer.is_fast and tokenizer.padding_side == tokenizer.truncation_side == 'right'
            and tokenizer.add_prefix_space is False, 'Tokenizer behavior differs from E1')
    require((tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (0, 2, 1), 'Unexpected RoBERTa special IDs')
    require(tokenizer.num_special_tokens_to_add(pair=True) == 4 and tokenizer.num_special_tokens_to_add(pair=False) == 2,
            'Native pair/single overhead differs from approved budgets')
    require(tokenizer.build_inputs_with_special_tokens([10], [11]) == [0, 10, 2, 2, 11, 2]
            and tokenizer.build_inputs_with_special_tokens([10]) == [0, 10, 2], 'Unsupported native special-token construction')


def token_budget(tutor: int, learner: int) -> tuple[int, int]:
    """Four pair specials; tutor prefix first, learner suffix from remaining budget."""
    require(type(tutor) is int and tutor > 0 and type(learner) is int and learner > 0, 'Invalid component lengths')
    retained_tutor = min(tutor, 252)
    return retained_tutor, min(learner, 252 - retained_tutor)


def encode_records(rows: list[Record], tokenizer: Any, config: Record) -> tuple[list[Record], Record]:
    """Encode one validated partition with separate per-target audit and tutor masks.

    Caller must obtain rows from prepare_records, and config from read_config.
    No tokenizer/model loader is provided. Right-pad masks separately if needed;
    neither mask nor audit belongs in classifier kwargs.
    """
    require(bool(rows), 'Empty E2 partition')
    require(config['experiment'] == 'E2' and config['tokenizer']['max_length'] == 256, 'Invalid encoding config')
    for row in rows: _prepared(row)
    require(len({r['example_id'] for r in rows}) == len(rows), 'Duplicate target IDs')
    require(len({r['assigned_split'] for r in rows}) == 1, 'Encode one partition at a time')
    validate_tokenizer(tokenizer)
    vocab_size = len(tokenizer)
    encoded = []
    for row in sorted(rows, key=lambda r: r['example_id']):
        def content(text: str) -> list[int]:
            ids = tokenizer(text, add_special_tokens=False, truncation=False, padding=False,
                            return_attention_mask=False)['input_ids']
            require(isinstance(ids, list) and bool(ids) and all(type(i) is int and 0 <= i < vocab_size for i in ids), 'Invalid content-token IDs')
            return list(ids)
        tutor = content(row['model_input']['tutor_text'])
        a = dict(row['audit'])
        present = a['context_present']
        learner = content(row['model_input']['learner_text']) if present else []
        if present:
            nt, nl = token_budget(len(tutor), len(learner))
            kept_learner = learner[-nl:] if nl else []
            ids = tokenizer.build_inputs_with_special_tokens(kept_learner, tutor[:nt])
            require(ids == [0, *kept_learner, 2, 2, *tutor[:nt], 2], 'Native pair construction changed')
            mask = [0] * (nl + 3) + [1] * nt + [0]
            item = {k: row[k] for k in ('example_id', 'label', 'label_id', 'assigned_split')}
            item.update(model_input={'input_ids': ids, 'attention_mask': [1] * len(ids)}, target_token_mask=mask)
        else:
            # Preserve frozen E1 behavior exactly, rather than emulate it with a pair.
            item = encode_e1([row], tokenizer, config)[0][0]
            nt, nl = sum(item['target_token_mask']), 0
            require(item['model_input']['input_ids'] == tokenizer.build_inputs_with_special_tokens(tutor[:254])
                    and nt == min(len(tutor), 254), 'Missing-context encoding differs from E1 single sequence')
        final_length = len(item['model_input']['input_ids'])
        require(final_length <= 256 and final_length == len(item['target_token_mask'])
                and sum(item['target_token_mask']) == nt > 0, 'Invalid final length/tutor mask')
        a.update(original_tutor_tokens=len(tutor), original_learner_tokens=len(learner), retained_tutor_tokens=nt,
                 retained_learner_tokens=nl, final_unpadded_length=final_length, special_token_count=4 if present else 2,
                 tutor_truncated=nt < len(tutor), learner_truncated=nl < len(learner),
                 context_discarded_by_budget=present and nl == 0)
        item['audit'] = a
        encoded.append(item)
    require(len(tokenizer) == vocab_size, 'Vocabulary size changed during encoding')
    stats = {'targets': len(encoded), 'max_length': 256}
    for flag in ('context_present', 'nonadjacent_context', 'tutor_truncated', 'learner_truncated', 'context_discarded_by_budget'):
        stats[flag] = sum(row['audit'][flag] for row in encoded)
    return encoded, stats


def pad_target_masks(rows: list[Record], padded_length: int) -> list[list[int]]:
    """Optional metadata collation; never supply these masks to the classifier."""
    require(type(padded_length) is int and 0 < padded_length <= 256, 'Invalid padded length')
    masks = []
    for row in rows:
        mask = row['target_token_mask']
        require(len(mask) == len(row['model_input']['input_ids']) <= padded_length, 'Tutor mask/padding length mismatch')
        masks.append([*mask, *([0] * (padded_length - len(mask)))])
    return masks
