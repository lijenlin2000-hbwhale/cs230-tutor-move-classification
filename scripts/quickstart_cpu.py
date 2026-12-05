"""Exercise the submitted research functions on invented dialogues and random CPU weights."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
# Reassemble the package namespace from the three distributed source directories.
sys.path.insert(0, str(ROOT/'science/snapshots/6af83ec/src'))
import tutoring_context
tutoring_context.__path__.extend(str(ROOT/'science'/d) for d in ('training', 'heldout'))

import numpy as np
import torch
from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaModel
from tutoring_context import e0a, e0b, e4_model, g11_inputs as inputs, g11_predict as predict, g11_score
from tutoring_context.validation import require
from probe_and_freeze import fit_probe, numeric_state, parameter_groups, scores
from synthetic_dialogues import fixtures, prefixes, tokenizer


def passed(label: str) -> None:
    print(f'{label:<43} PASS', flush=True)


def configuration(depth: int) -> RobertaConfig:
    return RobertaConfig(vocab_size=50265, hidden_size=16, intermediate_size=32,
                         num_attention_heads=2, num_hidden_layers=depth,
                         max_position_embeddings=258, hidden_dropout_prob=0.,
                         attention_probs_dropout_prob=0., id2label=dict(enumerate(inputs.LABELS)),
                         label2id={v:i for i,v in enumerate(inputs.LABELS)})


def load_inputs() -> tuple[dict, dict, dict]:
    dialogues, labels, assignment = fixtures()
    tok = tokenizer()
    populations, views = {}, {}
    for split in ('train', 'dev'):
        rows = prefixes(dialogues, assignment, split)
        ids = [r['target_id'] for r in rows]
        targets = inputs.prepare(rows, ids, lambda text: tok.encode(text).ids)
        require(len(targets) == 20 and {labels[k] for k in ids} == set(inputs.LABELS), 'fixture coverage')
        mapping = inputs.donors(targets)
        require(mapping.counts.get('exact', 0) > 0 and mapping.counts.get('missing', 0) > 0,
                'donor and opening branches required')
        for r in mapping.rows:
            if r['donor_id']:
                require(r['donor_component'] != r['recipient_component'] and r['gap'] == 0,
                        'synthetic donor eligibility or length')
        arms = {arm: [inputs.encode(arm,t,mapping) for t in targets] for arm in inputs.FAMILIES}
        for i,t in enumerate(targets):
            e1 = arms['E1'][i].sequences[0]
            e2 = arms['E2'][i].sequences[0]
            unrelated = arms['E2R-LM v2.1'][i].sequences[0]
            require(e1 == (0,*t.tutor.tokens[:254],2), 'tutor prefix')
            if t.learner is None:
                require(e1 == e2 == unrelated, 'missing-context branch')
            else:
                prefix = t.tutor.tokens[:252]
                budget = 252-len(prefix)
                for seq,body in ((e2,t.learner.tokens),(unrelated,mapping.bodies[t.target_id])):
                    tail = body[-budget:] if budget else ()
                    require(seq == (0,*tail,2,2,*prefix,2), 'context suffix or target preservation')
            k2, k4, hier = (arms[m][i] for m in ('E3-k2','E3-k4','E4'))
            require(k2.ledger == hier.ledger == k4.ledger[-len(k2.ledger):], 'retained history differs')
            require(k2.ledger[-1].body == t.tutor.tokens[:len(k2.ledger[-1].body)], 'retained target')
            require(all(sum(map(len,arms[m][i].sequences))<=256 for m in arms), 'budget')
        require(any(len(t.tutor.tokens)>254 for t in targets), 'missing truncation fixture')
        require(any(len(v.ledger)==5 for v in arms['E3-k4']), 'missing older history')
        require(any(t.learner and t.learner.index<t.tutor.index-1 for t in targets), 'nonadjacent learner')
        populations[split], views[split] = targets, arms
    for line in ('Canonical parsing, 8 components, 4 labels','E1/E2 tutor and learner inputs',
                 'E2R donor selection within each split','E3-k2/k4 and E4 retained content, budget'):
        passed(line)
    return populations, views, labels


def baselines(populations: dict, labels: dict) -> None:
    rows = {}
    for split,targets in populations.items():
        rows[split] = [dict(example_id=t.target_id, label=labels[t.target_id], assigned_split=split,
                            model_input={'tutor_text':inputs.encode('E0b',t).text}) for t in targets]
    train, dev = rows['train'], rows['dev']
    assignments = train+dev
    counts = {'train':len(train),'dev':len(dev)}
    maj = e0a.evaluate_e0a(train,dev,assignments,counts)
    cfg = json.loads((ROOT/'configs/e0.json').read_text())
    model, result, diagnostics = e0b.fit_evaluate(train,dev,assignments,counts,cfg)
    require(maj['majority_class']=='focus' and diagnostics['fit_calls']==1 and
            not diagnostics['convergence_warnings'] and 'teal' not in model['tfidf'].vocabulary_,
            'baseline fit partition or convergence')
    for values in (maj['metrics'],result['metrics']):
        require(np.array(values['confusion_matrix']).shape==(4,4) and
                np.sum(values['confusion_matrix'])==len(dev), 'baseline evaluation')
    passed('E0a majority and E0b TF-IDF + logistic fit')


def neural_checks(populations: dict, views: dict, labels: dict) -> None:
    y = {s:torch.tensor([inputs.LABELS.index(labels[t.target_id]) for t in batch])
         for s,batch in populations.items()}
    dev = views['dev']
    flat = RobertaForSequenceClassification(configuration(2)).eval()
    with torch.no_grad():
        for arm in ('E1','E2','E2R-LM v2.1','E3-k2','E3-k4'):
            output = flat(**predict.batch_args(dev[arm],False),labels=y['dev'])
            require(output.logits.shape==(len(y['dev']),4) and torch.isfinite(output.logits).all()
                    and torch.isfinite(output.loss), f'{arm} flat classifier')
    passed('Flat RoBERTa forward on five input policies')

    model = e4_model.build_model(RobertaModel(configuration(2),add_pooling_layer=False),hidden_width=8)
    batch = predict.batch_args(views['train']['E4'],True)
    logits = model(**batch)
    require(logits.shape==(len(y['train']),4) and torch.isfinite(logits).all(), 'E4 logits')
    require(set(batch['turn_lengths'].tolist()) >= {1,3}, 'variable-length GRU batch')
    groups,_ = e4_model.optimizer_groups(model)
    optimizer = torch.optim.AdamW(groups,lr=.001)
    loss = torch.nn.functional.cross_entropy(logits,y['train'])
    before = model.classifier.weight.detach().clone()
    loss.backward()
    require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()), 'E4 backward pass')
    optimizer.step()
    require(not torch.equal(before,model.classifier.weight) and torch.isfinite(model.classifier.weight).all(),
            'E4 optimizer step')
    passed('E4 shared RoBERTa, packed GRU and update')

    settings = json.loads((ROOT/'configs/scientific-settings.json').read_text())
    partial = RobertaForSequenceClassification(configuration(12)).eval()
    spec = settings['e1-p-seed42']['training']['optimizer']
    groups = parameter_groups(partial,spec)
    trainable = {id(p) for group in groups for p in group['params']}
    for i,layer in enumerate(partial.roberta.encoder.layer):
        require(all(p.requires_grad==(i>=8) for p in layer.parameters()), 'partial tune block boundary')
    require(all(not p.requires_grad for p in partial.roberta.embeddings.parameters()) and
            all(p.requires_grad for p in partial.classifier.parameters()) and
            trainable=={id(p) for p in partial.parameters() if p.requires_grad}, 'partial tune groups')
    # These are random encoder features. Probe input is detached before the sklearn fit.
    with torch.no_grad():
        states = {}
        for split in ('train','dev'):
            output = partial(**predict.batch_args(views[split]['E1-P'],False),output_hidden_states=True)
            require(output.logits.shape==(len(y[split]),4) and len(output.hidden_states)==13, '12-block interface')
            states[split] = [layer[:,0,:].numpy().copy() for layer in output.hidden_states]
    passed('E1-P embeddings/blocks 1–8 frozen')
    for train,dev_feats in zip(states['train'],states['dev'],strict=True):
        probe, info = fit_probe(train,y['train'].numpy(),settings['e1-l-seed42-level00'])
        values = scores(numeric_state(probe),dev_feats)
        require(info['converged'] and values.shape==(len(y['dev']),4) and
                np.array_equal(values.argmax(1),probe.predict(dev_feats)), 'probe predictions')
    passed('E1-L 13 first-token readouts and probes')

    actual = y['dev'].numpy()
    guesses = output.logits.argmax(1).numpy()
    cm = g11_score.confusion(actual,guesses)
    metrics = g11_score.metrics(cm)
    require(cm.shape==(4,4) and cm.sum()==len(actual) and all(cm.sum(1)>0) and
            metrics['accuracy']==np.mean(actual==guesses) and 0<=metrics['macro_f1']<=1, 'metrics')
    passed('Four-class confusion, accuracy and macro-F1')


def main() -> None:
    print('CS230 tutor-move classification — synthetic CPU quickstart', flush=True)
    print('Invented inputs and random weights. All checks are functional demonstrations.', flush=True)
    start = perf_counter()
    predict.cpu_policy()
    torch.manual_seed(42)
    populations, views, labels = load_inputs()
    baselines(populations,labels)
    neural_checks(populations,views,labels)
    print('EA1 human review / historical training      NOT COVERED')
    print(f'Overall result: PASS ({perf_counter()-start:.2f} s after imports)')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print('Overall result: FAIL',file=sys.stderr)
        raise
