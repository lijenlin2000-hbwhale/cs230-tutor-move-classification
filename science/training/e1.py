"""E1 only: offline pretrained loading, train fitting, and full-development selection.

Production requires externally verified pins and runtime metadata in the approved
configuration, a provisioned local model snapshot, and CUDA. No download fallback.
The injected engine in run_training permits synthetic tests without torch/HF.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any
import warnings

import numpy as np

from tutoring_context.canonical import LABELS, TAG, Record, digest, json_bytes
from tutoring_context.dataset import checked_bytes, project_path
from tutoring_context.e1_data import load_e1_data, read_config, require_pretrained_pins
from tutoring_context.evaluation import ID_TO_LABEL, LABEL_TO_ID, evaluate_dev
from tutoring_context.validation import require


def validate_config(config: Record) -> None:
    """Reject unsupported policies instead of silently ignoring frozen settings."""
    try:
        task, train, evaluate = config["task"], config["training"], config["evaluation"]
        require(task["num_labels"] == 4 and task["labels"] == list(LABELS)
                and task["label_to_id"] == dict(LABEL_TO_ID)
                and task["id_to_label"] == {str(i): v for i, v in ID_TO_LABEL.items()}, "Invalid four-class mapping")
        for key in ("epochs", "microbatch_size", "gradient_accumulation_steps", "effective_batch_size"):
            require(type(train[key]) is int and train[key] > 0, f"Invalid training.{key}")
        require(train["effective_batch_size"] == train["microbatch_size"] * train["gradient_accumulation_steps"],
                "Effective batch size mismatch")
        require(train["fit_partition"] == "train" and train["shuffle"] is True
                and train["drop_last"] is False and train["flush_partial_accumulation_at_epoch_end"] is True
                and train["loss"] == "cross_entropy" and train["class_weights"] is None
                and train["hyperparameter_search"] is None and train["precision"] == "fp16"
                and train["gradient_scaling"] is True and train["gradient_checkpointing"] is False,
                "Unsupported E1 training policy")
        optimizer, scheduler = train["optimizer"], train["scheduler"]
        require(optimizer["name"] == "AdamW" and optimizer["weight_decay_exclusions"] == ["bias", "LayerNorm.weight"],
                "Unsupported optimizer policy")
        for value in (optimizer["learning_rate"], optimizer["epsilon"], train["gradient_clipping_max_norm"]):
            require(isinstance(value, (int, float)) and math.isfinite(value) and value > 0, "Invalid optimizer scalar")
        require(math.isfinite(optimizer["weight_decay"]) and optimizer["weight_decay"] >= 0
                and len(optimizer["betas"]) == 2 and all(0 <= b < 1 for b in optimizer["betas"]), "Invalid AdamW parameters")
        require(scheduler["name"] == "linear" and 0 <= scheduler["warmup_ratio"] < 1
                and scheduler["warmup_steps_rounding"] == "ceil", "Unsupported scheduler")
        require(evaluate["partition"] == "dev" and evaluate["research_test_allowed"] is False
                and evaluate["frequency"] == "each_epoch" and evaluate["require_complete_population"] is True
                and evaluate["early_stopping"] is False and type(evaluate["batch_size"]) is int
                and evaluate["batch_size"] > 0 and evaluate["primary_metric"] == "macro_f1"
                and evaluate["label_order"] == list(LABELS) and evaluate["zero_division"] == 0
                and evaluate["evaluator"] == "tutoring_context.evaluation.evaluate_dev"
                and evaluate["checkpoint_selection"] == {"metric": "macro_f1", "direction": "maximize",
                                                        "tie_break": "earliest_epoch"}, "Unsupported development policy")
        tok, model, repro = config["tokenizer"], config["model"], config["reproducibility"]
        require(tok["max_length"] == 256 and tok["truncation"] is True and tok["truncation_side"] == "right"
                and tok["padding"] == "longest_in_batch" and tok["padding_side"] == "right"
                and tok["add_special_tokens"] is True and tok["retain_all_examples"] is True
                and tok["require_nonempty_target_tokens"] is True and tok["use_fast"] is True
                and tok["trust_remote_code"] is False, "Unsupported tokenizer policy")
        require(model["architecture"] == "RobertaForSequenceClassification" and model["fine_tune_encoder"] is True
                and model["trust_remote_code"] is False, "Unsupported model policy")
        require(type(repro["seed"]) is int and repro["python_hash_seed"] == repro["seed"]
                and repro["dataloader_workers"] == 0 and repro["sort_records_by"] == "example_id",
                "Unsupported seed/batching policy")
        for key in ("seed_python", "seed_numpy", "seed_torch_cpu_and_cuda", "seed_dataloader_generator_and_workers"):
            require(repro[key] is True, f"Required reproducibility setting: {key}")
        require(repro["cudnn_benchmark"] is False and repro["cudnn_deterministic"] is True
                and repro["torch_deterministic_algorithms"] is True
                and repro["deterministic_algorithms_warn_only"] is False
                and repro["cublas_workspace_config"] == ":4096:8", "Unsupported determinism settings")
        require(config["artifacts"]["overwrite"] is False, "Run overwrite is forbidden")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing or malformed E1 configuration field: {error}") from error


def load_config(path: Path) -> Record:
    """Use the validated input configuration reader, then validate training settings."""
    try:
        config = read_config(path)
        validate_config(config)
        return config
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing or malformed E1 configuration field: {error}") from error


def require_runtime(config: Record) -> None:
    """Production gate; unresolved runtime metadata must not silently become a run."""
    runtime = config["runtime"]
    require(runtime["validation_status"] == "verified", "E1 runtime validation is unresolved")
    require(runtime["target_python"] == f"{sys.version_info.major}.{sys.version_info.minor}", "Python runtime mismatch")
    versions = runtime["dependency_versions"]
    require(isinstance(versions, dict) and {"torch", "transformers", "tokenizers", "safetensors", "numpy", "scikit-learn"}
            <= versions.keys(), "Runtime dependency pins are incomplete")
    for name, version in versions.items():
        try:
            require(importlib.metadata.version(name) == version, f"Dependency version mismatch: {name}")
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError(f"Required package unavailable: {name}") from error
    require(isinstance(runtime["cuda_build"], str) and bool(runtime["cuda_build"]), "CUDA runtime pin is unresolved")
    require(os.environ.get("PYTHONHASHSEED") == str(config["reproducibility"]["python_hash_seed"]),
            "Launch with the configured PYTHONHASHSEED before Python starts")


def validate_records(data: dict[str, list[Record]], expected_counts: dict[str, int]) -> None:
    """Defend the model boundary even when an injected data loader is used."""
    require(set(data) == set(expected_counts) == {"train", "dev"}, "Only train/dev partitions are supported")
    seen: set[str] = set()
    for split in ("train", "dev"):
        require(len(data[split]) == expected_counts[split] > 0, f"Incomplete {split} population")
        for row in data[split]:
            tid = row.get("example_id")
            require(row.get("assigned_split") == split, "Non-train/dev record or incorrect split")
            require(isinstance(tid, str) and bool(tid.strip()) and tid not in seen, "Missing, duplicate or overlapping target ID")
            seen.add(tid)
            label = row.get("label")
            require(isinstance(label, str) and label in LABEL_TO_ID, "Unknown label")
            require(type(row.get("label_id")) is int and row["label_id"] == LABEL_TO_ID[label], "Numeric label mismatch")
            require(isinstance(row.get("model_input"), dict) and set(row["model_input"]) == {"tutor_text"},
                    "E1 permits tutor text only; metadata/context is forbidden")
            text = row["model_input"]["tutor_text"]
            require(isinstance(text, str) and bool(text.strip()) and TAG.search(text) is None, "Invalid clean tutor text")


def encode_records(rows: list[Record], tokenizer: Any, config: Record) -> tuple[list[Record], Record]:
    """Retain every target and an explicit tutor-token mask; never pass metadata to HF."""
    require(bool(rows), "Cannot tokenize an empty partition")
    encoded, lengths, truncated = [], [], 0
    for row in sorted(rows, key=lambda r: r["example_id"]):
        text = row["model_input"]["tutor_text"]
        full = tokenizer(text, add_special_tokens=True, truncation=False, padding=False)["input_ids"]
        tokens = tokenizer(text, add_special_tokens=True, truncation=True,
                           max_length=config["tokenizer"]["max_length"], padding=False,
                           return_attention_mask=True, return_special_tokens_mask=True)
        ids, attention, special = (tokens[k] for k in ("input_ids", "attention_mask", "special_tokens_mask"))
        require(0 < len(ids) <= config["tokenizer"]["max_length"] and len(ids) == len(attention) == len(special),
                "Tokenizer returned invalid lengths")
        require(all(type(i) is int and i >= 0 for i in ids) and all(i == 1 for i in attention)
                and all(i in (0, 1) for i in special) and any(i == 0 for i in special),
                "Tokenizer lost all target tokens or returned invalid masks")
        encoded.append({"example_id": row["example_id"], "label": row["label"], "label_id": row["label_id"],
                        "assigned_split": row["assigned_split"],
                        "model_input": {"input_ids": list(ids), "attention_mask": list(attention)},
                        "target_token_mask": [1 - i for i in special]})
        lengths.append(len(full))
        truncated += len(full) > len(ids)
    return encoded, {"targets": len(encoded), "truncated_targets": truncated,
                     "max_untruncated_tokens": max(lengths), "max_length": config["tokenizer"]["max_length"],
                     "target_token_rule": "non-special, attended positions; right padding adds zeros to the target mask"}


def accumulation_windows(rows: list[Record], batch_size: int, accumulation: int) -> Any:
    """Yield windows of microbatches, including every final partial batch/window."""
    require(batch_size > 0 and accumulation > 0, "Invalid batching sizes")
    for start in range(0, len(rows), batch_size * accumulation):
        window = rows[start:start + batch_size * accumulation]
        yield [window[i:i + batch_size] for i in range(0, len(window), batch_size)]


def learning_rate_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup/decay; step zero starts at zero as in HF's linear schedule."""
    if step < warmup:
        return step / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


def load_pretrained(config: Record) -> tuple[Any, Any, Record]:
    """Pinned local-cache-only HF path; imports/loaders run only when explicitly called."""
    require_pretrained_pins(config)
    from transformers import AutoTokenizer, RobertaForSequenceClassification
    from transformers.utils.hub import cached_file

    model_cfg, tok_cfg = config["model"], config["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(tok_cfg["identifier"], revision=tok_cfg["revision"],
                                              use_fast=True, trust_remote_code=False, local_files_only=True)
    require(tokenizer.is_fast and tokenizer.pad_token_id is not None, "Expected fast tokenizer with a padding token")
    tokenizer.padding_side, tokenizer.truncation_side = tok_cfg["padding_side"], tok_cfg["truncation_side"]
    model, loading = RobertaForSequenceClassification.from_pretrained(
        model_cfg["identifier"], revision=model_cfg["revision"], local_files_only=True,
        trust_remote_code=False, use_safetensors=True, num_labels=4,
        label2id=dict(LABEL_TO_ID), id2label=dict(ID_TO_LABEL), output_loading_info=True)
    require(model.config.num_labels == 4 and model.config.label2id == dict(LABEL_TO_ID)
            and model.config.id2label == dict(ID_TO_LABEL), "Model label configuration mismatch")
    require(not loading.get("mismatched_keys") and not loading.get("error_msgs")
            and all(k.startswith("classifier.") for k in loading.get("missing_keys", [])), "Pretrained encoder loading failed")
    files = {}
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
        path = cached_file(model_cfg["identifier"], name, revision=model_cfg["revision"], local_files_only=True,
                           _raise_exceptions_for_missing_entries=False)
        if path is not None:
            files[name] = digest(Path(path).read_bytes())
    require({"config.json", "model.safetensors"} <= files.keys(), "Missing pinned pretrained file hashes")
    require("tokenizer.json" in files or {"vocab.json", "merges.txt"} <= files.keys(), "Missing tokenizer file hashes")
    return model, tokenizer, {"loading_info": loading, "pretrained_file_sha256": files,
                              "model_config": model.config.to_dict(), "local_files_only": True}


class TorchEngine:
    """Single-device torch operations; orchestration below is independently mockable."""

    def __init__(self, model: Any, tokenizer: Any, config: Record, train_size: int, torch: Any) -> None:
        self.torch, self.model, self.tokenizer, self.config = torch, model, tokenizer, config
        self.device = torch.device("cuda:0")
        self.model.to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            (no_decay if any(name.endswith(suffix) for suffix in config["training"]["optimizer"]["weight_decay_exclusions"])
             else decay).append(parameter)
        cfg = config["training"]["optimizer"]
        self.optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
            lr=cfg["learning_rate"], betas=tuple(cfg["betas"]), eps=cfg["epsilon"])
        self.total_steps = math.ceil(train_size / config["training"]["effective_batch_size"]) * config["training"]["epochs"]
        self.warmup_steps = math.ceil(self.total_steps * config["training"]["scheduler"]["warmup_ratio"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: learning_rate_factor(step, self.warmup_steps, self.total_steps))
        self.scaler = torch.amp.GradScaler("cuda")

    def order(self, size: int, seed: int, epoch: int) -> list[int]:
        generator = self.torch.Generator().manual_seed(seed + epoch)
        return self.torch.randperm(size, generator=generator).tolist()

    def _forward(self, batch: list[Record]) -> tuple[Any, Any]:
        torch = self.torch
        inputs = self.tokenizer.pad([{key: list(value) for key, value in r["model_input"].items()}
                                     for r in batch], padding=True, return_tensors="pt")
        require(set(inputs) == {"input_ids", "attention_mask"}, "Non-model metadata in forward inputs")
        labels = torch.tensor([r["label_id"] for r in batch], dtype=torch.long, device=self.device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = self.model(**{key: value.to(self.device) for key, value in inputs.items()}).logits
            require(tuple(logits.shape) == (len(batch), 4), "Expected four logits per target")
            require(bool(torch.isfinite(logits).all().item()), "Non-finite logits")
            loss = torch.nn.functional.cross_entropy(logits, labels)
        require(math.isfinite(float(loss.detach().item())), "Non-finite classification loss")
        return loss, logits

    def zero_grad(self) -> None:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

    def train_batch(self, batch: list[Record], weight: float) -> float:
        loss, _ = self._forward(batch)
        self.scaler.scale(loss * weight).backward()
        return float(loss.detach().item())

    def step(self) -> Record:
        self.scaler.unscale_(self.optimizer)
        norm = float(self.torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config["training"]["gradient_clipping_max_norm"]).item())
        old_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        stepped = self.scaler.get_scale() >= old_scale
        require(math.isfinite(norm) or not stepped, "Non-finite gradient norm without an AMP-skipped update")
        if stepped:
            self.scheduler.step()
        return {"optimizer_step": stepped, "gradient_norm": norm if math.isfinite(norm) else None,
                "learning_rate": self.optimizer.param_groups[0]["lr"], "amp_scale": self.scaler.get_scale()}

    def evaluate_batch(self, batch: list[Record]) -> tuple[float, list[list[float]]]:
        self.model.eval()
        with self.torch.no_grad():
            loss, logits = self._forward(batch)
        return float(loss.item()), logits.float().cpu().tolist()

    def save(self, path: Path, epoch: int) -> None:
        path.mkdir(exist_ok=True)
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        self.torch.save({"epoch": epoch, "optimizer": self.optimizer.state_dict(),
                         "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                         "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                         "torch_rng": self.torch.get_rng_state(), "cuda_rng": self.torch.cuda.get_rng_state_all()},
                        path / "training_state.pt")

    def load(self, path: Path) -> None:
        restored = type(self.model).from_pretrained(path, local_files_only=True)
        self.model.load_state_dict(restored.state_dict())
        del restored
        # Only reload the trusted training state written by this run, never an arbitrary pickle.
        state = self.torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        self.torch.set_rng_state(state["torch_rng"])
        self.torch.cuda.set_rng_state_all(state["cuda_rng"])

    def info(self) -> Record:
        return {"device": str(self.device), "gpu": self.torch.cuda.get_device_name(0),
                "cuda_build": self.torch.version.cuda, "planned_optimizer_steps": self.total_steps,
                "warmup_steps": self.warmup_steps, "optimizer_defaults": self.optimizer.defaults,
                "peak_gpu_memory_bytes": self.torch.cuda.max_memory_allocated(0)}


def evaluate_records(rows: list[Record], engine: Any, batch_size: int) -> tuple[Record, float]:
    """Full-dev predictions are keyed by ID; all metrics come from evaluate_dev."""
    require(batch_size > 0 and bool(rows), "Empty dev population or invalid evaluation batch")
    require(all(r["assigned_split"] == "dev" for r in rows), "Only development evaluation is allowed")
    require(len({r["example_id"] for r in rows}) == len(rows), "Duplicate evaluation target IDs")
    predictions, loss_sum = [], 0.0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        loss, logits = engine.evaluate_batch(batch)
        logits = np.asarray(logits, dtype=float)
        require(math.isfinite(loss), "Non-finite development loss")
        require(logits.shape == (len(batch), 4) and bool(np.isfinite(logits).all()), "Invalid four-class logits")
        loss_sum += loss * len(batch)
        for row, values in zip(batch, logits.tolist(), strict=True):
            predictions.append({"target_id": row["example_id"], "predicted_label": ID_TO_LABEL[int(np.argmax(values))],
                                "assigned_split": "dev", "logits": values})
    return evaluate_dev(rows, predictions), loss_sum / len(rows)


def run_training(data: dict[str, list[Record]], config: Record, engine: Any, output: Path, *,
                 expected_counts: dict[str, int], metadata: Record) -> Record:
    """E1 orchestration. CLI supplies frozen counts; tests supply explicit synthetic counts.

    Operational choices: in-process batching (zero workers), torch shuffle seeded
    seed+zero-based-epoch, sample-weighted accumulation including partial windows,
    best-only checkpoint writes, and one final dev pass to verify checkpoint reload.
    No early stopping, resume CLI, distributed execution, or hyperparameter search.
    """
    validate_config(config)
    validate_records(data, expected_counts)
    require(not output.exists(), "Run directory already exists; refusing overwrite")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    run = copy.deepcopy(metadata)
    run.update(experiment="E1", config=config, status="running", seed=config["reproducibility"]["seed"])
    counts = Counter(row["label"] for row in data["train"])
    run.update(train_class_counts={label: counts[label] for label in LABELS},
               missing_training_classes=[label for label in LABELS if counts[label] == 0])
    history, training_windows, best, best_epoch = [], [], None, None
    caught: list[Any] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            train, train_tokens = encode_records(data["train"], engine.tokenizer, config)
            dev, dev_tokens = encode_records(data["dev"], engine.tokenizer, config)
            for split in ("train", "dev"):
                (output / f"{split}_ids.json").write_bytes(json_bytes(sorted(r["example_id"] for r in data[split])))
            (output / "tokenization.json").write_bytes(json_bytes({"train": train_tokens, "dev": dev_tokens}))
            cfg = config["training"]
            for epoch in range(1, cfg["epochs"] + 1):
                order = engine.order(len(train), config["reproducibility"]["seed"], epoch - 1)
                require(sorted(order) == list(range(len(train))), "Training shuffle lost or duplicated targets")
                epoch_loss = 0.0
                for batches in accumulation_windows([train[i] for i in order], cfg["microbatch_size"], cfg["gradient_accumulation_steps"]):
                    size = sum(map(len, batches))
                    engine.zero_grad()
                    window_loss = 0.0
                    for batch in batches:
                        loss = engine.train_batch(batch, len(batch) / size)
                        require(math.isfinite(loss), "Non-finite training loss")
                        window_loss += loss * len(batch)
                    step = engine.step()
                    training_windows.append({"epoch": epoch, "targets": size, "loss": window_loss / size, **step})
                    epoch_loss += window_loss
                result, dev_loss = evaluate_records(dev, engine, config["evaluation"]["batch_size"])
                history.append({"epoch": epoch, "train_loss": epoch_loss / len(train), "dev_loss": dev_loss,
                                "metrics": result["metrics"]})
                if best is None or result["metrics"]["macro_f1"] > best["metrics"]["macro_f1"]:
                    engine.save(output / "best", epoch)
                    best, best_epoch = result, epoch
                (output / "history.json").write_bytes(json_bytes({"epochs": history, "training_windows": training_windows}))
            require(best is not None, "No checkpoint was selected")
            engine.load(output / "best")
            final, _ = evaluate_records(dev, engine, config["evaluation"]["batch_size"])
            require(final["metrics"] == best["metrics"] and np.allclose(
                [r["logits"] for r in final["predictions"]], [r["logits"] for r in best["predictions"]],
                rtol=1e-6, atol=1e-6), "Reloaded best checkpoint differs from selected development predictions")
            (output / "metrics.json").write_bytes(json_bytes(final["metrics"]))
            (output / "dev_predictions.jsonl").write_bytes(b"".join(json_bytes(r) for r in final["predictions"]))
            run.update(status="complete", selected_epoch=best_epoch, selected_macro_f1=final["metrics"]["macro_f1"],
                       checkpoint="best", train_targets=len(train), dev_targets=len(dev),
                       optimizer_updates=sum(w["optimizer_step"] for w in training_windows),
                       amp_skipped_updates=sum(not w["optimizer_step"] for w in training_windows),
                       hardware=engine.info(), runtime_seconds=time.monotonic() - started,
                       warnings=run.get("warnings", []) + [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
                       checkpoint_sha256={str(p.relative_to(output)): digest(p.read_bytes())
                                          for p in sorted((output / "best").rglob("*")) if p.is_file()},
                       batching="zero workers; torch.randperm(seed + zero_based_epoch); sample-weighted partial windows",
                       final_evaluation="reloaded best checkpoint verification; no further selection",
                       reproducibility_limit="GPU/AMP floating-point results may vary across hardware and library versions")
            (output / "run.json").write_bytes(json_bytes(run))
            return run
    except Exception as error:
        run.update(status="failed", error=f"{type(error).__name__}: {error}", runtime_seconds=time.monotonic() - started,
                   warnings=run.get("warnings", []) + [{"category": w.category.__name__, "message": str(w.message)} for w in caught])
        (output / "run.json").write_bytes(json_bytes(run))
        raise


def initialize_torch(config: Record) -> Any:
    """Seed before head initialization; set CUDA determinism environment before import."""
    repro = config["reproducibility"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = repro["cublas_workspace_config"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    require(torch.cuda.is_available(), "Frozen FP16 protocol requires CUDA; CPU fallback is forbidden")
    require(torch.version.cuda == config["runtime"]["cuda_build"], "PyTorch CUDA build mismatch")
    require("T4" in torch.cuda.get_device_name(0), "Configured T4 runtime does not match the visible GPU")
    seed = repro["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = repro["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = repro["cudnn_deterministic"]
    torch.use_deterministic_algorithms(repro["torch_deterministic_algorithms"], warn_only=False)
    torch.cuda.reset_peak_memory_stats(0)
    return torch


def main() -> None:
    """Production entrypoint; current unresolved config intentionally fails preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/e1.json"))
    parser.add_argument("--run-id")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = args.config if args.config.is_absolute() else root / args.config
    raw_config = checked_bytes(path)
    config = load_config(path)
    require_pretrained_pins(config)
    require_runtime(config)
    output = project_path(root, config["artifacts"]["directory"])
    if args.run_id is not None:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id) is not None, "Invalid run ID")
        output = project_path(root, f"runs/{args.run_id}")
    require(output.parent == root / "runs" and not output.exists(), "Output must be a new runs/ directory")
    torch = initialize_torch(config)
    # Integrity-only loader reads are authorized. Its returned records are strictly train/dev.
    data = load_e1_data(path, project_root=root)
    validate_records(data, config["dataset"]["expected_counts"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, tokenizer, loaded = load_pretrained(config)
    engine = TorchEngine(model, tokenizer, config, len(data["train"]), torch)
    require(checked_bytes(path) == raw_config, "Configuration changed during initialization")
    manifest = json.loads(checked_bytes(project_path(root, config["dataset"]["manifest"]),
                                       config["dataset"]["manifest_sha256"]))

    def git(*arguments: str) -> str:
        return subprocess.run(["git", "--no-optional-locks", *arguments], cwd=root,
                              capture_output=True, text=True, check=True).stdout.strip()

    status = git("status", "--porcelain=v1")
    sources = sorted((root / "src/tutoring_context").glob("*.py")) + [root / "tests/test_e1.py"]
    metadata = {"experiment_id": output.name, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "config_sha256": digest(raw_config),
                "dataset": {**config["dataset"], "source_checksums": manifest["source_checksums"],
                            "artifact_sha256": manifest["artifact_sha256"]},
                "model": config["model"], "tokenizer": config["tokenizer"], "pretrained": loaded,
                "git": {"commit": git("rev-parse", "HEAD"), "dirty": bool(status), "status_porcelain": status},
                "implementation_sha256": {str(p.relative_to(root)): digest(p.read_bytes()) for p in sources},
                "environment": {"python": sys.version, "executable": sys.executable,
                                "distributions": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()))},
                "driver": subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                         capture_output=True, text=True, check=True).stdout.strip(),
                "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
                "artifacts": ["best/", "metrics.json", "history.json", "tokenization.json", "dev_predictions.jsonl", "train_ids.json", "dev_ids.json"],
                "test_policy": "integrity-only reads in frozen loader; train/dev-only model access; research test sealed"}
    result = run_training(data, config, engine, output, expected_counts=config["dataset"]["expected_counts"], metadata=metadata)
    print(json.dumps({key: result[key] for key in ("experiment_id", "status", "selected_epoch", "selected_macro_f1")}, indent=2))


if __name__ == "__main__":
    main()
