"""Verbatim, in-memory definitions from two B.3 modules with archival I/O imports.
scripts/check_package.py checks each definition against its original source.
"""
from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits
from tutoring_context.canonical import Record
from tutoring_context.validation import require



class ProbeFailure(ValueError):
    """A record-free, inspectable convergence failure; never a retry signal."""

    def __init__(self, diagnostics: Record) -> None:
        self.diagnostics = diagnostics
        super().__init__('Frozen probe convergence/parameter validation failed')


def new_pipeline(config: Record) -> Pipeline:
    """Construct a fresh estimator, with no shared scaler or warm start."""
    scaler, probe = config['probe']['pipeline']
    return Pipeline([('scaler', StandardScaler(**scaler['parameters'])),
                     ('probe', LogisticRegression(**probe['parameters']))])


def numeric_state(pipeline: Pipeline) -> dict[str, np.ndarray]:
    """Export nonexecutable scaler/linear parameters only."""
    scaler, probe = pipeline['scaler'], pipeline['probe']
    return {'mean': scaler.mean_, 'var': scaler.var_, 'scale': scaler.scale_,
            'classes': probe.classes_, 'coef': probe.coef_, 'intercept': probe.intercept_}


def validate_state(state: dict[str, np.ndarray], dimension: int) -> None:
    """Reject malformed state, class remapping, nonfinite and invalid scales."""
    require(set(state) == {'mean', 'var', 'scale', 'classes', 'coef', 'intercept'}, 'Unexpected probe state fields')
    require(all(v.shape == (dimension,) for k, v in state.items() if k in ('mean', 'var', 'scale'))
            and state['coef'].shape == (4, dimension) and state['intercept'].shape == (4,)
            and state['classes'].dtype.kind in 'iu' and np.array_equal(state['classes'], np.arange(4))
            and all(v.dtype.kind in 'fiu' and np.isfinite(v).all() for v in state.values())
            and (state['scale'] > 0).all() and (state['var'] >= 0).all(), 'Invalid numeric probe state')


def scores(state: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    """Train-fitted affine standardization and linear scores; no fitting path."""
    validate_state(state, features.shape[1])
    require(features.ndim == 2 and np.isfinite(features).all(), 'Invalid prediction features')
    value = (np.asarray(features, dtype=np.float64) - state['mean']) / state['scale']
    result = value @ state['coef'].T + state['intercept']
    require(np.isfinite(result).all(), 'Nonfinite probe predictions')
    return result


def fit_probe(features: np.ndarray, train_labels: np.ndarray, config: Record) -> tuple[Pipeline, Record]:
    """No dev argument exists; enforce convergence before exposing a fitted probe."""
    x = np.ascontiguousarray(features, dtype=np.float64)
    y = np.asarray(train_labels)
    require(x.ndim == 2 and x.shape[0] == len(y) and np.isfinite(x).all()
            and y.ndim == 1 and y.dtype.kind in 'iu' and np.array_equal(np.unique(y), np.arange(4)),
            'Invalid training features or missing training classes')
    pipeline = new_pipeline(config)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=4):
        warnings.simplefilter('always')
        pipeline.fit(x, y)
        threadpools = threadpool_info()
    state = numeric_state(pipeline)
    iterations = pipeline['probe'].n_iter_.tolist()
    diagnostics = {'fit_seconds': time.perf_counter() - start, 'n_iter': iterations,
                   'threadpools': threadpools,
                   'warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in captured],
                   'parameters': config['probe']['pipeline'],
                   'zero_variance_columns': int(np.count_nonzero(state['var'] == 0)),
                   'converged': not any(issubclass(w.category, ConvergenceWarning) for w in captured)
                   and max(iterations) < 2000}
    if not diagnostics['converged']:
        raise ProbeFailure(diagnostics)
    try:
        validate_state(state, x.shape[1])
    except ValueError:
        diagnostics['converged'] = False
        raise ProbeFailure(diagnostics) from None
    return pipeline, diagnostics


FROZEN_LAYERS = tuple(range(8))


TRAINABLE_LAYERS = tuple(range(8, 12))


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
