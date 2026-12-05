"""Invented problems in the canonical parser's record format. No external inputs."""
from __future__ import annotations

import hashlib
from tutoring_context import canonical, splitting
from tutoring_context.validation import require
from tokenizers import Tokenizer, models, pre_tokenizers


def tokenizer() -> Tokenizer:
    """A fixed byte-level alphabet with no learned merges or external vocabulary."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({char: number for number, char in enumerate(alphabet, 4)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return tok


def fixtures() -> tuple[list, dict, dict]:
    dialogues, labels, assignment = [], {}, {}
    # Equal-length distinct words ensure admissible exact donor matches in each split.
    for i, tile in enumerate(('jade', 'pink', 'blue', 'gray', 'teal', 'gold', 'ruby', 'aqua')):
        target = 'Which tile could start the next row?'
        if tile in ('gray', 'aqua'):
            target += ' Count one tile.' * 32
        text = '|EOM|'.join([
            f'Teacher: (focus) Lay out a row of {tile} tiles.',
            f'Student: My first strip is {tile}.',
            'Teacher: (probing) Why did you double the strip?',
            f'Student: I count four {tile} tiles.',
            f'Teacher: (focus) {target}',
            'Teacher: (telling) Each new strip needs four tiles.',
            'Teacher: (generic) Thanks for drawing your strip.',
        ])
        raw = dict(qid=i, scenario=1, question=f'Build a border with {tile} tiles.',
                   ground_truth='four', student_incorrect_solution='three',
                   student_profile='Pupil', teacher_described_confusion='counting strips',
                   conversation=text)
        raw.update({'self-correctness': 'Yes', 'self-typical-confusion': 3, 'self-typical-interactions': 3})
        dialogue, annotations, issues = canonical.parse_record(
            raw, 'train', i+1, 'synthetic', hashlib.sha256(canonical.json_bytes(raw)).hexdigest())
        require(not issues, 'malformed fixture')
        dialogues.append(dialogue)
        labels.update({r['turn_id']: r['label'] for r in annotations})
        assignment[dialogue['dialogue_id']] = 'train' if i < 4 else 'dev'
    splitting.assign_groups(dialogues, [])
    require(len({d['group_id'] for d in dialogues}) == 8, 'distinct synthetic problem components')
    return dialogues, labels, assignment


def prefixes(dialogues: list, assignment: dict, split: str) -> list[dict]:
    """Label-free G11 schema. Its required 'test' literal is an interface field."""
    rows = []
    for dialogue in dialogues:
        did = dialogue['dialogue_id']
        if assignment[did] != split:
            continue
        turns = []
        for t in dialogue['turns']:
            turns.append(dict(index=t['turn_index'], turn_id=t['turn_id'], role=t['role'], text=t['clean_text']))
            if t['role'] == 'teacher':
                rows.append(dict(target_id=t['turn_id'], dialogue=did, component=dialogue['group_id'],
                                 split='test', turns=turns.copy()))
    return rows
