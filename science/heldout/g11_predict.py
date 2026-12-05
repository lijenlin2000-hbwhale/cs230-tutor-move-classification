"""Inference kernels for explicit artificial objects. No path-based loaders in R1A."""
from __future__ import annotations

import io
import gzip
import json
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from tutoring_context.g11_inputs import LABELS, View, require, sha


def production_load(*args: object, **kwargs: object) -> None:
    """Fail before path conversion, discovery, deserialization or credential lookup."""
    raise PermissionError("Real model, tokenizer and fitted-pipeline loading disabled in R1A")


def check_pipeline_provenance(run: dict, trusted: dict, runtime_versions: dict) -> None:
    """Metadata check only. Future custody must independently supply the trusted run binding.

    Matching these fields never admits pickle loading. R1A uses only a fabricated
    predictor object. A production loader would also need a confined worker and a
    separate owner receipt attesting producer, original bytes and environment.
    """
    fields = {"producer", "run_sha256", "config_sha256", "pipeline_sha256", "versions", "native_classes"}
    require(set(trusted) == set(run) == fields and run == trusted, "unbound pipeline provenance")
    require(run["versions"] == runtime_versions and
            {"joblib", "scikit-learn", "numpy", "scipy"} <= set(runtime_versions), "pipeline environment")
    require(tuple(run["native_classes"]) == ("focus", "generic", "probing", "telling"), "pipeline class order")


def cpu_policy() -> None:
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def strict_restore(model: Any, state: Mapping, labels: Sequence[str]) -> Any:
    import torch
    require(tuple(labels) == LABELS, "class order")
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "id2label"):
        require(cfg.id2label == dict(enumerate(LABELS)) and
                cfg.label2id == {v:i for i,v in enumerate(LABELS)}, "model class order")
    expected = model.state_dict()
    require(set(state) == set(expected), "state keys")
    for key, ref in expected.items():
        value = state[key]
        require(isinstance(value, torch.Tensor) and value.device.type == ref.device.type == "cpu"
                and value.shape == ref.shape and value.dtype == ref.dtype, f"state contract {key}")
        if value.is_floating_point():
            require(value.dtype == torch.float32 and torch.isfinite(value).all().item(), f"state dtype/finite {key}")
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()


def restore_synthetic_safetensors(model: Any, payload: bytes, labels: Sequence[str]) -> Any:
    from safetensors.torch import load
    return strict_restore(model, load(payload), labels)


def hierarchical(encoder: Any, hidden_width: int) -> Any:
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

    class Hierarchical(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.gru = nn.GRU(encoder.config.hidden_size, hidden_width, num_layers=1, bias=True,
                              batch_first=True, dropout=0.0, bidirectional=False)
            self.classifier = nn.Linear(hidden_width, 4)

        def forward(self, input_ids, attention_mask, turn_lengths):
            sizes = turn_lengths.tolist()
            require(all(1 <= n <= 3 for n in sizes) and sum(sizes) == input_ids.size(0), "turn lengths")
            states = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                  return_dict=True).last_hidden_state[:, 0, :]
            chronological = pad_sequence(torch.split(states, sizes), batch_first=True)
            packed = pack_padded_sequence(chronological, turn_lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            _, last = self.gru(packed)
            return self.classifier(last[-1])

    return Hierarchical()


def tiny_roberta(config: dict, *, gru_width: int | None = None) -> Any:
    """In-memory, artificial config only. Production requires a separately admitted config."""
    require(set(config) == {"hidden_size", "num_attention_heads", "vocab_size", "num_hidden_layers",
                            "intermediate_size", "id2label", "label2id"}, "synthetic config schema")
    require(config["id2label"] == dict(enumerate(LABELS)) and
            config["label2id"] == {v:k for k,v in enumerate(LABELS)}, "config class order")
    require(0 < config["hidden_size"] <= 32 and 0 < config["num_hidden_layers"] <= 2
            and 4 <= config["vocab_size"] <= 50265 and 0 < config["intermediate_size"] <= 128
            and 0 < config["num_attention_heads"] <= config["hidden_size"], "tiny dimensions required")
    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaModel
    cfg = RobertaConfig(**config)
    if gru_width is None:
        return RobertaForSequenceClassification(cfg)
    require(0 < gru_width <= 32, "tiny GRU required")
    return hierarchical(RobertaModel(cfg, add_pooling_layer=False), gru_width)


def synthetic_checkpoint(config_bytes: bytes, state_bytes: bytes, *, pins: dict[str, str],
                         gru_width: int | None = None) -> Any:
    """Load artificial in-memory bytes only; no filename, Hub API, or pretrained call."""
    require(len(config_bytes) <= 4096 and len(state_bytes) <= 16*1024**2, "tiny fixture bounds")
    require(pins == {"config": sha(config_bytes), "state": sha(state_bytes)}, "fixture pins")
    config = json.loads(config_bytes)
    require(config.get("id2label") == {str(i): label for i,label in enumerate(LABELS)}, "config class map")
    config["id2label"] = dict(enumerate(LABELS))
    model = tiny_roberta(config, gru_width=gru_width)
    return restore_synthetic_safetensors(model, state_bytes, LABELS)


def batch_args(views: Sequence[View], e4: bool, extra_pad: int = 0) -> dict:
    import torch
    require(bool(views) and type(extra_pad) is int and extra_pad >= 0, "empty batch or padding")
    seqs, lengths = [], []
    for v in views:
        lengths.append(len(v.sequences))
        require((1 <= lengths[-1] <= 3 if e4 else lengths[-1] == 1)
                and sum(map(len, v.sequences)) <= 256, "sequence budget or real turns")
        for ids in v.sequences:
            require(len(ids) >= (5 if e4 else 2) and ids[0] == 0 and ids[-1] == 2
                    and all(type(i) is int and 0 <= i < 50265 for i in ids), "invalid encoder row")
            seqs.append(ids)
    width = max(map(len, seqs))+extra_pad
    require(width <= 256, "overlong padded row")
    args = dict(input_ids=torch.tensor([(*s, *((1,)*(width-len(s)))) for s in seqs], dtype=torch.long),
                attention_mask=torch.tensor([[1]*len(s)+[0]*(width-len(s)) for s in seqs], dtype=torch.long))
    if e4:
        args["turn_lengths"] = torch.tensor(lengths, dtype=torch.long)
    return args


def neural(model: Any, ids: Sequence[str], views: Sequence[View], *, e4: bool = False,
           batch_size: int = 8, extra_pad: int = 0) -> list[dict]:
    import torch
    require(len(views) == len(ids) == len(set(ids)) > 0 and type(batch_size) is int and batch_size > 0
            and all(isinstance(k,str) and k.startswith("synth-") for k in ids), "prediction frame")
    cpu_policy()
    require(all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
            "model must already be CPU FP32")
    model.eval()
    rows = []
    with torch.inference_mode(), torch.autocast("cpu", enabled=False):
        for start in range(0,len(ids),batch_size):
            part = views[start:start+batch_size]
            output = model(**batch_args(part, e4, extra_pad))
            logits = output if e4 else output.logits
            require(logits.shape == (len(part),4) and logits.device.type == "cpu" and
                    logits.dtype == torch.float32 and torch.isfinite(logits).all().item(), "invalid logits")
            for tid, vector in zip(ids[start:start+batch_size],logits.tolist(),strict=True):
                rows.append(dict(target_id=tid, assigned_split="synthetic", logits=vector,
                                 predicted_label=LABELS[vector.index(max(vector))]))
    return rows


def baseline(ids: Sequence[str], views: Sequence[View], *, rule: str | None = None,
             predictor: Any = None) -> list[dict]:
    require(len(ids) == len(set(ids)) == len(views) > 0 and
            all(isinstance(k,str) and k.startswith("synth-") for k in ids), "baseline frame")
    require((rule is None) != (predictor is None), "one fitted reference required")
    if predictor is None:
        require(rule in LABELS and all(v == View() for v in views), "fitted rule input")
        labels = [rule]*len(ids)
    else:
        require(tuple(predictor.classes_) == ("focus","generic","probing","telling"), "native classes")
        require(all(isinstance(v.text,str) and not v.sequences for v in views), "pipeline input")
        labels = predictor.predict([v.text for v in views])
    require(len(labels) == len(ids) and all(label in LABELS for label in labels), "baseline outputs")
    return [dict(target_id=i, assigned_split="synthetic", predicted_label=str(v))
            for i,v in zip(ids,labels,strict=True)]


def sequential(cells: Sequence[str], construct: Callable, predict: Callable, publish: Callable) -> None:
    """Publish each complete cell before constructing the next model; no model cache."""
    for cell in cells:
        model = construct(cell)
        try:
            publish(cell, predict(cell, model))
        finally:
            del model


def synthetic_archive(payload: bytes, expected: Mapping[str, tuple[int,str]]) -> dict[str,bytes]:
    """Verify a tiny fabricated best/ archive in memory. Never extract to the filesystem."""
    names = {"best/"+name for name in ("model.safetensors","config.json","merges.txt","tokenizer.json",
             "tokenizer_config.json","vocab.json","special_tokens_map.json","training_state.pt")}
    require(set(expected) == names and len(payload) <= 2**20, "synthetic archive contract")
    found, result = set(), {}
    if payload.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as compressed:
            payload = compressed.read(2**20 + 1)
    require(len(payload) <= 2**20, "expanded fixture too large")
    with tarfile.open(fileobj=io.BytesIO(payload),mode="r:") as archive:
        for m in archive:
            if m.isdir() and m.name == "best" and m.name not in found:
                found.add(m.name)
                continue
            require(m.name in names and str(PurePosixPath(m.name)) == m.name and m.isfile()
                    and not m.issparse() and m.name not in found and
                    0 <= m.size == expected[m.name][0] <= 65536, "unsafe archive member")
            found.add(m.name)
            data = archive.extractfile(m).read(m.size)
            require(len(data) == m.size and sha(data) == expected[m.name][1], "archive member digest")
            if m.name != "best/training_state.pt":
                result[m.name] = data
    require(found-{"best"} == names, "missing archive members")
    return result
