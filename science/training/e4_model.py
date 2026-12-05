"""Minimal provisional shared encoder/GRU. Native libraries are imported lazily."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

from tutoring_context.canonical import Record
from tutoring_context.validation import require


def seed_candidate(seed: int) -> Any:
    """Seed before model construction; hash/CUBLAS settings precede process start."""
    require(type(seed) is int and seed in (42, 43, 44), 'E4 unprespecified seed')
    require(os.environ.get('PYTHONHASHSEED') == str(seed)
            and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
            'Start native process with prescribed hash/CUBLAS environment')
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    return torch


def build_model(encoder: Any, hidden_width: int = 256) -> Any:
    """One encoder call for all real turns, packed forward GRU, final valid state.

    Tests may inject a tiny freshly initialized RoBERTa; production must use
    load_candidate_model. No optimizer updates or data access occur here.
    """
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

    class HierarchicalRobertaGRU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.gru = nn.GRU(encoder.config.hidden_size, hidden_width, num_layers=1,
                              bias=True, batch_first=True, dropout=0.0, bidirectional=False)
            self.classifier = nn.Linear(hidden_width, 4, bias=True)
            for parameter in self.parameters():
                parameter.requires_grad_(True)

        def forward(self, input_ids: Any, attention_mask: Any, turn_lengths: Any) -> Any:
            require(input_ids.ndim == 2 and input_ids.shape == attention_mask.shape
                    and input_ids.dtype == torch.long and attention_mask.dtype == torch.long,
                    'E4 token/mask shape or dtype differs')
            raw_lengths = torch.as_tensor(turn_lengths, device='cpu')
            require(raw_lengths.dtype in (torch.int32, torch.int64), 'E4 lengths must be integer counts')
            lengths = raw_lengths.to(dtype=torch.long)
            require(lengths.ndim == 1 and lengths.numel() > 0
                    and bool(((lengths >= 1) & (lengths <= 3)).all())
                    and int(lengths.sum()) == input_ids.shape[0], 'E4 invalid real-turn lengths')
            require(bool(((attention_mask == 0) | (attention_mask == 1)).all())
                    and bool((attention_mask[:, 0] == 1).all())
                    and bool((attention_mask[:, 1:] <= attention_mask[:, :-1]).all()),
                    'E4 invalid right-padding mask')
            counts = attention_mask.sum(dim=1)
            require(bool((counts >= 5).all()) and input_ids.shape[1] <= 256,
                    'E4 invalid per-turn content length')
            require(bool((input_ids[:, 0] == 0).all())
                    and bool((input_ids.gather(1, (counts - 1).unsqueeze(1)) == 2).all())
                    and bool((input_ids[attention_mask == 0] == 1).all()),
                    'E4 wrapper/padding differs')
            require(all(int(c.sum()) <= 256 for c in torch.split(counts, lengths.tolist())),
                    'E4 summed-token budget differs')
            vectors = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                   return_dict=True).last_hidden_state[:, 0, :]
            ordered = pad_sequence(torch.split(vectors, lengths.tolist()), batch_first=True)
            packed = pack_padded_sequence(ordered, lengths, batch_first=True, enforce_sorted=False)
            # Implicit zero initial state is fresh for every target/call. h_n is
            # restored to original batch order by PyTorch's PackedSequence logic.
            _, hidden = self.gru(packed)
            return self.classifier(hidden[-1])

    return HierarchicalRobertaGRU()


def parameter_counts(model: Any) -> Record:
    """Native named-module counts, including actual trainability."""
    result = {name: sum(p.numel() for p in getattr(model, name).parameters())
              for name in ('encoder', 'gru', 'classifier')}
    result['total'] = sum(result.values())
    result['trainable'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return result


def optimizer_groups(model: Any, weight_decay: float = .01) -> tuple[list[Record], Record]:
    """Preserve encoder/head bias exclusions and explicitly exclude GRU biases."""
    names: Record = {'decay': [], 'no_decay': []}
    parameters: Record = {'decay': [], 'no_decay': []}
    for name, parameter in model.named_parameters():
        require(parameter.requires_grad, 'E4 unexpectedly frozen parameter')
        excluded = name.endswith(('bias', 'LayerNorm.weight')) or name in (
            'gru.bias_ih_l0', 'gru.bias_hh_l0')
        group = 'no_decay' if excluded else 'decay'
        names[group].append(name)
        parameters[group].append(parameter)
    require({'gru.bias_ih_l0', 'gru.bias_hh_l0'} <= set(names['no_decay']),
            'E4 recurrent bias missing from no-decay group')
    return ([{'params': parameters['decay'], 'weight_decay': weight_decay},
             {'params': parameters['no_decay'], 'weight_decay': 0.0}], names)


def load_candidate_model(snapshot: Path, seed: int = 42) -> Any:
    """Offline fresh original base only, after six-member checksum validation.

    Native loading is pending authorization/validation; this is never called by
    the local audit CLI. No tokenizer is constructed or downloaded.
    """
    from tutoring_context.e1_l_artifacts import file_hash
    from tutoring_context.e4_contract import expected_parameters, load_candidate
    cfg = load_candidate()
    require(snapshot.is_dir() and snapshot.absolute() == snapshot.resolve(), 'E4 unsafe cache path')
    for name, pin in cfg['pretrained_member_sha256'].items():
        require(file_hash(snapshot / name) == pin, 'E4 original pretrained member differs')
    seed_candidate(seed)
    from transformers import RobertaModel
    encoder, info = RobertaModel.from_pretrained(
        str(snapshot), add_pooling_layer=False, local_files_only=True,
        trust_remote_code=False, output_loading_info=True)
    require(not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'],
            'E4 original encoder loading failure')
    # Original RoBERTa masked-LM/pooler payload keys may be unused, never silently
    # accept unexpected encoder keys. Record the complete diagnostics natively.
    require(all(k.startswith(('lm_head.', 'pooler.')) for k in info['unexpected_keys']),
            'E4 unexpected pretrained keys')
    model = build_model(encoder)
    counts = parameter_counts(model)
    require(counts == {**expected_parameters(), 'trainable': expected_parameters()['total']},
            'E4 native parameter count differs')
    model.loading_diagnostics = info
    return model
