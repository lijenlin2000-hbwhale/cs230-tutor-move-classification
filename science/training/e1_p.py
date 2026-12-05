"""Partial RoBERTa training on the frozen E1 tutor-only input contract."""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

from tutoring_context import e1
from tutoring_context.canonical import Record, digest, json_bytes
from tutoring_context.e1_l_artifacts import inventory
from tutoring_context.e2r_lm_audit import strict_json
from tutoring_context.e4_boundary import checked_path, read_bytes
from tutoring_context.e3_k2_contract import ROOT, load_config as frozen_k2_config
from tutoring_context.replication_training import frozen_config
from tutoring_context.validation import require

PROPOSAL = ROOT / 'configs/e1_p_seed42.proposed.json'
FROZEN_LAYERS = tuple(range(8))
TRAINABLE_LAYERS = tuple(range(8, 12))


CONFIG_PINS = {
    42: 'b6d6ec5db3c154a07a073a5cc5c402c6b4ae2159b6fe892aed1ac249ff520d3a',
    43: '8c8183218ac196c9798788a1f962e5a366a81837e5d08dc115fbe2bfcaed73c3',
    44: '047943dc0aa96e6547a90fd05d210243d49952248b89d454f7c0c3816d0e20c8',
}
REVISION = 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'
# Ordered (ID, split, gold label, label ID) rows in the authenticated shared population.
IDENTITIES = {
    'train': 'b7679172bbd2a2b054422acd5b2160f36d1c77dfd0900966fb506e48ae46c966',
    'dev': '3775e58b84688356558b54e27c3010de136bc92b2c81e74809bae42fc8d7f713',
}


def seed_config(seed: int, path: Path | None = None) -> Record:
    """Read exactly the amended seed configuration. Never fall back to the legacy proposal."""
    require(type(seed) is int and seed in CONFIG_PINS, 'Unknown E1-P seed')
    expected = ROOT / f'configs/exploratory_three_seed_v1/e1_p_seed{seed}.proposed.json'
    require(path is None or path.absolute() == expected, 'Unexpected E1-P configuration path')
    cfg = strict_json(read_bytes(expected, CONFIG_PINS[seed]))
    policy = cfg['parameter_policy']
    output = f'runs/e1-p-mathdial-v1-exploratory-three-seed-v1-seed{seed}-dev'
    require(cfg['experiment'] == policy['experiment'] == 'E1-P'
            and cfg['reproducibility']['seed'] == cfg['reproducibility']['python_hash_seed'] == policy['seed'] == seed
            and cfg['artifacts']['directory'] == policy['output'] == output
            and cfg['model']['revision'] == REVISION and policy['initialization'] == 'fresh_original_pretrained_base'
            and policy['freeze_embeddings'] is True and policy['train_classification_head'] is True
            and policy['frozen_encoder_layers'] == list(FROZEN_LAYERS)
            and policy['trainable_encoder_layers'] == list(TRAINABLE_LAYERS), 'E1-P policy differs')
    e1.require_pretrained_pins(cfg)
    e1.validate_config(cfg)
    return cfg


def new_destination(path: Path, expected: Path) -> None:
    require(path.absolute() == expected and not checked_path(path, exists=False).exists(),
            'Expected a new designated E1-P destination')


def training_inputs() -> dict[str, list[Record]]:
    """Training only. Reuse the certified projection and authenticate every ordered identity."""
    from tutoring_context.replication_training import COUNTS, load_inputs, validate_population

    data = load_inputs('E1')
    validate_population(data)
    e1.validate_records(data, COUNTS)
    for split, rows in data.items():
        identities = (json_bytes({key: row[key] for key in ('example_id', 'assigned_split', 'label', 'label_id')})
                      for row in rows)
        require(digest(b''.join(identities)) == IDENTITIES[split], 'Original target order or gold label differs')
    return data


def resolve_config() -> Record:
    """Overlay the reviewed policy on the authenticated resolved E1 settings."""
    cfg = strict_json(PROPOSAL.read_bytes())
    policy = {
        'experiment': 'E1-P', 'base_condition': 'E1', 'seed': 42,
        'initialization': 'fresh_original_pretrained_base', 'freeze_embeddings': True,
        'frozen_encoder_layers': list(FROZEN_LAYERS), 'trainable_encoder_layers': list(TRAINABLE_LAYERS),
        'train_classification_head': True, 'output': 'runs/e1-p-mathdial-v1-seed42-dev',
        'execution_authorized': False,
    }
    base = frozen_config(policy['base_condition'])
    require(base['reproducibility']['seed'] == base['reproducibility']['python_hash_seed'] == policy['seed'],
            'Resolved E1 seed differs')
    k2 = frozen_k2_config()
    require(base['model'] == k2['model'] and base['tokenizer']['revision'] == k2['tokenizer']['revision'],
            'E1 and k2 original pretrained pin authority differs')
    base.update(experiment=policy['experiment'], status='exploratory_proposal',
                parameter_policy=policy, pretrained_member_sha256=k2['pretrained_member_sha256'])
    base['artifacts']['directory'] = policy['output']
    require(cfg == base, 'E1-P configuration differs from authenticated E1 and partial tuning proposal')
    e1.require_pretrained_pins(cfg)
    e1.validate_config(cfg)
    return cfg


def parameter_groups(model: Any, optimizer: Record) -> list[Record]:
    """Partition the entire RoBERTa model before mutation and group trainable tensors."""
    layers = model.roberta.encoder.layer
    require(len(layers) == len(FROZEN_LAYERS) + len(TRAINABLE_LAYERS), 'Expected 12 RoBERTa layers')
    modules = [model.roberta.embeddings, *layers, model.classifier]
    names = ['roberta.embeddings', *[f'roberta.encoder.layer.{i}' for i in range(len(layers))], 'classifier']
    frozen_modules = {names[0], *(f'roberta.encoder.layer.{i}' for i in FROZEN_LAYERS)}
    params = dict(model.named_parameters())
    expected, frozen = {}, set()
    for prefix, module in zip(names, modules, strict=True):
        members = {f'{prefix}.{name}': parameter for name, parameter in module.named_parameters()}
        require(bool(members), f'No parameters under {prefix}')
        expected.update(members)
        if prefix in frozen_modules:
            frozen.update(members)
    require(params.keys() == expected.keys() and all(params[n] is expected[n] for n in params),
            'Unexpected or shared RoBERTa parameter')
    require(all(parameter.grad is None for parameter in params.values()), 'Expected a model with no gradients')

    decay, no_decay = [], []
    exclusions = tuple(optimizer['weight_decay_exclusions'])
    for name, parameter in params.items():
        trainable = name not in frozen
        parameter.requires_grad_(trainable)
        if trainable:
            (no_decay if name.endswith(exclusions) else decay).append(parameter)
    return [{'params': decay, 'weight_decay': optimizer['weight_decay']},
            {'params': no_decay, 'weight_decay': 0.0}]


def checkpoint_labels(path: Path, pin: str) -> None:
    """Verify the class identities in the inventory-pinned serialized configuration."""
    config = strict_json(read_bytes(path, pin))
    require(config.get('id2label') == {str(i): label for i, label in e1.ID_TO_LABEL.items()}
            and config.get('label2id') == dict(e1.LABEL_TO_ID)
            and all(type(i) is int for i in config['label2id'].values())
            and type(config.get('num_labels', 4)) is int and config.get('num_labels', 4) == 4,
            'Checkpoint four-class label mapping differs')


class PartialTorchEngine(e1.TorchEngine):
    """Reuse E1 engine methods with a trainable-only optimizer at construction."""

    def __init__(self, model: Any, tokenizer: Any, config: Record, train_size: int, torch: Any,
                 *, seed: int | None = None) -> None:
        expected = resolve_config() if seed is None else seed_config(seed)
        require(config == expected, 'Partial engine configuration differs from requested protocol')
        self._checkpoint: tuple[Path, Record] | None = None
        self.torch, self.model, self.tokenizer, self.config = torch, model, tokenizer, config
        self.device = torch.device('cuda:0')
        self.model.to(self.device)
        train = config['training']
        cfg = train['optimizer']
        self.optimizer = torch.optim.AdamW(parameter_groups(model, cfg), lr=cfg['learning_rate'],
                                           betas=tuple(cfg['betas']), eps=cfg['epsilon'])
        self.total_steps = math.ceil(train_size / train['effective_batch_size']) * train['epochs']
        self.warmup_steps = math.ceil(self.total_steps * train['scheduler']['warmup_ratio'])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: e1.learning_rate_factor(step, self.warmup_steps, self.total_steps))
        self.scaler = torch.amp.GradScaler('cuda')
        if seed is not None:
            optimizer_inventory(self)

    def save(self, path: Path, epoch: int) -> None:
        """Bind the trusted E1 pickle and HF files to this engine invocation."""
        if self._checkpoint is None:
            new_destination(path, path.absolute())
        else:
            self._verify_checkpoint(path)
        super().save(path, epoch)
        files = inventory(path)
        checkpoint_labels(path / 'config.json', files['config.json']['sha256'])
        self._checkpoint = (path.absolute(), files)

    def _verify_checkpoint(self, path: Path) -> None:
        require(self._checkpoint is not None and path.absolute() == self._checkpoint[0]
                and inventory(path) == self._checkpoint[1], 'Foreign or changed E1-P checkpoint')

    def verify_checkpoint_labels(self, path: Path) -> None:
        require(self._checkpoint is not None and path.absolute() == self._checkpoint[0], 'Foreign checkpoint path')
        checkpoint_labels(path / 'config.json', self._checkpoint[1]['config.json']['sha256'])

    def load(self, path: Path) -> None:
        self._verify_checkpoint(path)
        super().load(path)
        self.verify_checkpoint_labels(path)
        require(self.model.config.id2label == dict(e1.ID_TO_LABEL)
                and self.model.config.label2id == dict(e1.LABEL_TO_ID), 'Restored model labels differ')


def optimizer_inventory(engine: PartialTorchEngine) -> Record:
    """Independent name-based oracle over the constructed model and live AdamW groups."""
    cfg = engine.config['training']['optimizer']
    opt = engine.optimizer
    require(type(opt) is engine.torch.optim.AdamW and len(opt.param_groups) == 2
            and opt.defaults['lr'] == cfg['learning_rate'] and opt.defaults['betas'] == tuple(cfg['betas'])
            and opt.defaults['eps'] == cfg['epsilon'], 'Expected E1 AdamW')
    sections = ['roberta.embeddings', *(f'roberta.encoder.layer.{i}' for i in range(12)), 'classifier']
    stats = {name: {'tensors': 0, 'elements': 0} for name in sections}
    expected = [{}, {}]
    seen = set()
    total = trainable = 0
    for name, p in engine.model.named_parameters(remove_duplicate=False):
        match = re.fullmatch(r'(roberta\.embeddings|roberta\.encoder\.layer\.\d+|classifier)\.(.+)', name)
        require(match is not None and match[1] in stats and id(p) not in seen, 'Unknown or shared model parameter')
        seen.add(id(p))
        section = match[1]
        active = section == 'classifier' or (section.startswith('roberta.encoder.layer.')
                                              and int(section.rsplit('.', 1)[1]) >= 8)
        require(p.requires_grad == active, f'Incorrect freeze mask: {name}')
        stats[section]['tensors'] += 1
        stats[section]['elements'] += p.numel()
        total += p.numel()
        if active:
            trainable += p.numel()
            expected[int(name.endswith(('bias', 'LayerNorm.weight')))][id(p)] = name
    require(all(s['tensors'] for s in stats.values()), 'Missing model module')
    groups = []
    for group, members, decay in zip(opt.param_groups, expected, (cfg['weight_decay'], 0.0), strict=True):
        ids = [id(p) for p in group['params']]
        require(len(ids) == len(members) and set(ids) == members.keys(), 'Wrong AdamW membership')
        lr = cfg['learning_rate'] * e1.learning_rate_factor(engine.scheduler.last_epoch,
                                                            engine.warmup_steps, engine.total_steps)
        require(group['weight_decay'] == decay and group['initial_lr'] == cfg['learning_rate'] and group['lr'] == lr
                and group['betas'] == tuple(cfg['betas']) and group['eps'] == cfg['epsilon'],
                'Wrong AdamW hyperparameters')
        groups.append({'names_sha256': digest(json_bytes(sorted(members.values()))), 'tensors': len(ids),
                       'elements': sum(p.numel() for p in group['params']), 'weight_decay': decay})
    schedule = {'steps': engine.total_steps, 'warmup': engine.warmup_steps, 'epoch': engine.scheduler.last_epoch,
                'base_lrs': list(engine.scheduler.base_lrs), 'group_lrs': [g['lr'] for g in opt.param_groups],
                'betas': list(opt.defaults['betas']), 'eps': opt.defaults['eps']}
    return {'optimization': schedule, 'modules': stats, 'total': total, 'trainable': trainable,
            'frozen': total - trainable, 'groups': groups}
