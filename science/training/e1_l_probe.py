"""Identical train-only standardized multinomial probes and numeric serialization."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Callable
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from tutoring_context.canonical import Record
from tutoring_context.e1_l_artifacts import file_hash, write_json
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


def load_state(path: Path, dimension: int) -> dict[str, np.ndarray]:
    """Load numeric arrays only, refusing arbitrary pickles and extra state."""
    with np.load(path, allow_pickle=False) as archive:
        state = {k: archive[k] for k in archive.files}
    validate_state(state, dimension)
    return state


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


def fit_all(stage: Path, feature_loader: Callable[[int], np.ndarray], train_labels: np.ndarray,
            config: Record, *, progress: Callable[[], None] | None = None) -> Record:
    """Fit all 13 levels before returning the gate needed for dev scoring."""
    folder = stage / 'probes'
    folder.mkdir(parents=True)
    receipts = []
    started = time.perf_counter()
    for level in range(13):
        features = feature_loader(level)
        try:
            pipeline, diagnostics = fit_probe(features, train_labels, config)
        except ProbeFailure as error:
            write_json(folder / 'failed_fit.json', {'level': level, **error.diagnostics,
                                                   'completed_levels': receipts, 'dev_scoring_started': False})
            raise
        state = numeric_state(pipeline)
        if level == 0:
            require(np.count_nonzero(state['var']) == 0
                    and np.all(pipeline['scaler'].transform(np.asarray(features[:8], dtype=np.float64)) == 0),
                    'Level-0 scaler amplified numerical noise')
        path = folder / f'level_{level:02d}.npz'
        with path.open('xb') as stream:
            np.savez(stream, **state)
        loaded = load_state(path, features.shape[1])
        with threadpool_limits(limits=4):
            reference_scores = pipeline.decision_function(np.asarray(features[:8], dtype=np.float64))
            restored_scores = scores(loaded, features[:8])
        require(np.allclose(reference_scores, restored_scores, rtol=1e-12, atol=1e-12)
                and np.array_equal(np.argmax(reference_scores, axis=1), np.argmax(restored_scores, axis=1)),
                'Numeric probe round-trip differs')
        receipts.append({'level': level, 'state_sha256': file_hash(path), 'round_trip_passed': True, **diagnostics})
        require(time.perf_counter() - started <= config['resource_gates']['maximum_total_probe_fit_hours'] * 3600,
                'Probe fitting time gate exceeded')
        if progress:
            progress()
        del features, pipeline, state, loaded
    gate = {'all_levels_converged': True, 'levels': receipts, 'dev_scoring_started': False}
    write_json(folder / 'fit_receipts.json', gate)
    return gate
