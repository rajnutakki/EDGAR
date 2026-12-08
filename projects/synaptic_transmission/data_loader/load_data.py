"""Data loading and rollout hooks for synaptic-transmission discovery.

One EDGAR sample is one experiment.  Its observations are the protocols run on
that experiment, so one parameter set is shared across every protocol in a
sample.  Protocols have different recording times and are padded with NaNs;
``stim`` is the dense, 0.1 ms stimulus grid used by the rollout.
``_protocol_stim`` is its post-equilibration view; its length supplies the
static scan boundary needed to evaluate state drift without retaining the
entire state trajectory during fitting.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import csv

from edgar.scoring.utils import eval_fingerprint as default_eval_fingerprint

DT = 0.1
DEFAULT_DATA_PATH = "/home/rajah/projects/synaptic_transmission/dataset/data.npz"
DEFAULT_DISCOVERY_EQUILIBRATION_MS = 30_000.0
DEFAULT_VALIDATION_EQUILIBRATION_MS = 24_000.0
EQUILIBRATION_WINDOW_MS = 500.0


def _data_file(data_path: str) -> Path:
    path = Path(data_path or DEFAULT_DATA_PATH)
    if path.is_dir():
        path /= "data.npz"
    if not path.exists():
        raise FileNotFoundError(f"Synaptic-transmission dataset not found: {path}")
    return path


def _load_protocol(npz, dataset_name: str, equilibration_ms: float):
    """
    Returns: time (ms) - time in ms from start of the protocol, (n_observations,)
             release (SV) - release observations at each time point (n_observations,)
             grid - time indices on the DT grid, including equilibration time (n_observations,)
    """
    time = np.asarray(npz[f"{dataset_name}__time_ms"], dtype=np.float64)
    release = np.asarray(npz[f"{dataset_name}__release_sv"], dtype=np.float64)
    if time.ndim != 1 or release.ndim != 1 or time.shape != release.shape:
        raise ValueError(
            f"{dataset_name}: time and release must be matching 1-D arrays"
        )
    if time.size == 0 or not np.isclose(time[0], 0.0):
        raise ValueError(f"{dataset_name}: observations must start at time zero")
    if np.any(np.diff(time) <= 0.0) or not np.all(np.isfinite(time)):
        raise ValueError(
            f"{dataset_name}: times must be finite and strictly increasing"
        )
    equilibration_steps = equilibration_ms / DT
    grid = time / DT + equilibration_steps
    if not np.allclose(grid, np.rint(grid), rtol=0.0, atol=1e-6):
        raise ValueError(f"{dataset_name}: times must lie on the {DT} ms grid")
    return time, release, np.asarray(np.rint(grid), dtype=np.int32)


def _equilibration_stim(equilibration_ms: float) -> np.ndarray:
    if not np.isfinite(equilibration_ms) or equilibration_ms < 0.0:
        raise ValueError("equilibration_ms must be finite and non-negative")
    steps = equilibration_ms / DT
    if not np.isclose(steps, np.rint(steps), rtol=0.0, atol=1e-6):
        raise ValueError(f"equilibration_ms must lie on the {DT} ms grid")
    return np.zeros((1, int(np.rint(steps))), dtype=np.float64)


def _make_split(npz, folds: tuple[tuple[str, ...], ...], equilibration_ms: float):
    """Build a batched split, with one leave-one-out fold per sample."""
    protocols_by_fold = [
        [_load_protocol(npz, name, equilibration_ms) for name in names]
        for names in folds
    ]
    n_samples = len(protocols_by_fold)
    n_protocols = max(len(protocols) for protocols in protocols_by_fold)
    n_observations = max(
        time.size for protocols in protocols_by_fold for (time, _, _) in protocols
    )
    max_observation_index = max(
        int(obs_indices[-1])
        for protocols in protocols_by_fold
        for (_, _, obs_indices) in protocols
    )

    time = np.full((n_samples, n_protocols, n_observations), np.nan, dtype=np.float64)
    release = np.full_like(time, np.nan)
    observation_index = np.full(
        (n_samples, n_protocols, n_observations), -1, dtype=np.int32
    )
    stim = np.zeros(
        (n_samples, n_protocols, max_observation_index + 1), dtype=np.float64
    )

    for sample_index, protocols in enumerate(protocols_by_fold):
        for protocol_index, (
            protocol_time,
            protocol_release,
            observation_indices,
        ) in enumerate(protocols):
            n_obs = protocol_time.size
            time[sample_index, protocol_index, :n_obs] = protocol_time
            release[sample_index, protocol_index, :n_obs] = protocol_release
            observation_index[sample_index, protocol_index, :n_obs] = (
                observation_indices
            )
            stim[sample_index, protocol_index, observation_indices] = 1.0

    equilibration_steps = int(np.rint(equilibration_ms / DT))
    return {
        "release": release,
        "time": time,
        "stim": stim,
        # A view of the protocol grid supplies a static equilibration boundary
        # under JIT; unlike array values, its length is known during tracing.
        "_protocol_stim": stim[:, :, equilibration_steps:],
        "_observation_index": observation_index,
        "_equilibration_time": np.full(
            (n_samples, n_protocols), equilibration_ms, dtype=np.float64
        ),
    }


def load_data(
    data_path: str = "",
    discovery_equilibration_ms: float = DEFAULT_DISCOVERY_EQUILIBRATION_MS,
    validation_equilibration_ms: float = DEFAULT_VALIDATION_EQUILIBRATION_MS,
    train_on_all_data: bool = False,
    **kwargs,
):
    """Load protocol splits for discovery and validation.

    By default, each leave-one-dataset-out fold is an EDGAR sample with its own
    fitted parameters, and the test set holds out one dataset. If
    ``train_on_all_data`` is true, each split instead has one sample containing
    all datasets as protocols in both its train and test data. In either mode,
    each protocol contributes equally to ``loss_fn``'s mean protocol RMSE.
    """
    discovery_datasets = ("dataset_01", "dataset_02", "dataset_03", "dataset_04")
    validation_datasets = (
        "dataset_05",
        "dataset_06",
        "dataset_07",
        "dataset_08",
        "dataset_09",
    )

    def leave_one_out_folds(datasets):
        return tuple(
            tuple(name for name in datasets if name != held_out)
            for held_out in datasets
        )

    if train_on_all_data:
        discovery_train_folds = discovery_test_folds = (discovery_datasets,)
        validation_train_folds = validation_test_folds = (validation_datasets,)
    else:
        discovery_train_folds = leave_one_out_folds(discovery_datasets)
        discovery_test_folds = tuple((name,) for name in discovery_datasets)
        validation_train_folds = leave_one_out_folds(validation_datasets)
        validation_test_folds = tuple((name,) for name in validation_datasets)

    with np.load(_data_file(data_path), allow_pickle=False) as npz:
        disc_train = _make_split(
            npz,
            discovery_train_folds,
            discovery_equilibration_ms,
        )
        disc_test = _make_split(
            npz,
            discovery_test_folds,
            discovery_equilibration_ms,
        )
        val_train = _make_split(
            npz,
            validation_train_folds,
            validation_equilibration_ms,
        )
        val_test = _make_split(
            npz,
            validation_test_folds,
            validation_equilibration_ms,
        )

    X_eval = {key: value[:1].copy() for key, value in disc_train.items()}
    X_eval["_sample_indices"] = np.array([0], dtype=np.int32)
    return ((disc_train, disc_test), (val_train, val_test), X_eval)


def _initial_state(model_fn, params: dict) -> dict:
    """Build a model's fixed or structurally derived initial state."""
    initial_state_fn = getattr(model_fn, "INITIAL_STATE", None)
    if not callable(initial_state_fn):
        raise ValueError("synaptic models must define callable model.INITIAL_STATE")
    return initial_state_fn(params)


@partial(jax.jit, static_argnames=("model_fn",))
def apply_model(model_fn, data, params):
    """Return dense plotting traces and a per-protocol drift penalty.

    Loader data include ``_protocol_stim``, whose length fixes the equilibration
    boundary at tracing time. Three scans isolate the short penalty window, so
    fitting can eliminate state outputs outside it. Full traces are retained
    for plotting. Older data without this field use an online accumulator.
    """
    stim = data["stim"]

    def per_sample(stim_s, equilibration_s, params_s):

        init_hidden_state = _initial_state(model_fn, params_s)
        window_steps = int(EQUILIBRATION_WINDOW_MS / DT)

        def per_protocol(stim_p, equilibration_ms):
            def transition(carry, stimulus):
                hidden_state, release_prev = carry
                new_hidden_state, release_next = model_fn(
                    hidden_state,
                    {"stim_prev": stimulus, "release_prev": release_prev},
                    params_s,
                )
                return (new_hidden_state, release_next), {
                    **new_hidden_state,
                    "release": release_next,
                }

            if "_protocol_stim" in data:
                equilibration_steps = stim_p.shape[0] - data["_protocol_stim"].shape[-1]
                window_start = equilibration_steps - window_steps - 1
                if 0 <= window_start and equilibration_steps <= stim_p.shape[0]:
                    carry = (init_hidden_state, jnp.zeros((), dtype=stim_p.dtype))
                    carry, before = jax.lax.scan(
                        transition, carry, stim_p[:window_start]
                    )
                    carry, window = jax.lax.scan(
                        transition, carry, stim_p[window_start:equilibration_steps]
                    )
                    _, after = jax.lax.scan(
                        transition, carry, stim_p[equilibration_steps:]
                    )
                    dense_output = jax.tree_util.tree_map(
                        lambda a, b, c: jnp.concatenate((a, b, c)),
                        before,
                        window,
                        after,
                    )
                    dense_output["time"] = jnp.arange(stim_p.shape[0]) * DT
                    dense_output["_equilibration_penalty"] = jnp.mean(
                        jnp.stack(
                            [
                                jnp.sqrt(jnp.sum(jnp.diff(window[name]) ** 2))
                                for name in init_hidden_state
                            ]
                        )
                    )
                    return dense_output

            # Match dynamic_slice's negative-index wrapping and start clamping.
            start = jnp.rint(equilibration_ms / DT).astype(jnp.int32) - window_steps - 1
            start = jnp.where(start < 0, start + stim_p.shape[0], start)
            start = jnp.clip(start, 0, stim_p.shape[0] - window_steps - 1)

            def step(carry, inputs):
                hidden_state, release_prev, squared_changes = carry
                index, stimulus = inputs
                (new_hidden_state, release_next), output = transition(
                    (hidden_state, release_prev), stimulus
                )
                in_window = (index > start) & (index <= start + window_steps)
                squared_changes = jax.tree_util.tree_map(
                    lambda total, new, old: (
                        total + jnp.where(in_window, (new - old) ** 2, 0.0)
                    ),
                    squared_changes,
                    new_hidden_state,
                    hidden_state,
                )
                return (new_hidden_state, release_next, squared_changes), output

            initial_release = jnp.zeros((), dtype=stim_p.dtype)
            initial_changes = jax.tree_util.tree_map(jnp.zeros_like, init_hidden_state)
            (_, _, squared_changes), dense_output = jax.lax.scan(
                step,
                (init_hidden_state, initial_release, initial_changes),
                (jnp.arange(stim_p.shape[0]), stim_p),
            )
            dense_output["time"] = jnp.arange(stim_p.shape[0]) * DT
            dense_output["_equilibration_penalty"] = jnp.mean(
                jnp.stack(
                    [
                        jnp.sqrt(total)
                        for total in jax.tree_util.tree_leaves(squared_changes)
                    ]
                )
            )
            return dense_output

        return jax.vmap(per_protocol)(stim_s, equilibration_s)

    return jax.vmap(per_sample)(stim, data["_equilibration_time"], params)


def eval_fingerprint(model_fn, params, X_eval, apply_model_fn):
    """Build a fingerprint from release predictions at one protocol's observations.

    Only the first protocol in ``X_eval`` is rolled out. The returned fingerprint
    contains release predictions at its observed event times; padded or missing
    observations are zeroed. Parameter/sample selection follows EDGAR's default
    fingerprint helper.
    """
    # Keep the sample dimension and _sample_indices, but avoid rolling out the
    # remaining protocols. All other project data fields have protocol axis 1.
    protocol_data = {
        key: value[:, :1] if key != "_sample_indices" else value
        for key, value in X_eval.items()
    }
    model_output = default_eval_fingerprint(
        model_fn, params, protocol_data, apply_model_fn
    )

    observation_index = protocol_data["_observation_index"]
    safe_index = jnp.maximum(observation_index, 0)
    release = jnp.take_along_axis(model_output["release"], safe_index, axis=-1)
    valid = (observation_index >= 0) & jnp.isfinite(protocol_data["release"])
    return jnp.where(valid, release, 0.0)


def release_rmse(model_output, data):
    """Return each sample's mean protocol RMSE over non-padded observations.

    Observations are pooled within each protocol to compute its RMSE; protocol
    RMSEs are then averaged equally within each sample. EDGAR averages the
    returned per-sample losses across samples.
    """
    target = data["release"]  # (n_samples, n_protocols, n_observations)
    observation_index = data["_observation_index"]
    valid = (observation_index >= 0) & jnp.isfinite(target)

    # Preserve the sample and protocol axes while selecting from dense rollout time.
    safe_index = jnp.maximum(observation_index, 0)
    predicted_release = jnp.take_along_axis(
        model_output["release"], safe_index, axis=-1
    )
    residual = jnp.where(valid, predicted_release - target, 0.0)
    squared_error = residual**2
    counts = jnp.sum(valid, axis=-1)
    mean_squared_error = jnp.sum(squared_error, axis=-1) / jnp.maximum(counts, 1)
    protocol_rmse = jnp.sqrt(mean_squared_error)
    valid_protocols = counts > 0
    protocol_count = jnp.sum(valid_protocols, axis=1)
    sample_loss = jnp.sum(
        jnp.where(valid_protocols, protocol_rmse, 0.0), axis=1
    ) / jnp.maximum(protocol_count, 1)
    return sample_loss


def equilibration_penalty(model_output, data):
    """Return the unweighted per-sample state-drift penalty.

    For each protocol, this averages the temporal L2 change of each state
    variable over its final 10 ms of equilibration, then averages over
    protocols. State variables are treated equally as specified by the project
    objective. Uses the online accumulator when available; otherwise computes
    the same penalty from dense traces. ``time`` and ``release`` are not states.
    """
    if "_equilibration_penalty" in model_output:
        return jnp.mean(model_output["_equilibration_penalty"], axis=1)

    state_names = [key for key in model_output if key not in {"release", "time"}]
    if not state_names:
        raise ValueError("equilibration penalty requires at least one state variable")

    equilibration_steps = jnp.rint(data["_equilibration_time"] / DT).astype(jnp.int32)
    window_steps = int(EQUILIBRATION_WINDOW_MS / DT)
    start_indices = equilibration_steps - window_steps - 1

    per_state_norms = []
    for name in state_names:
        traces = model_output[name]

        def window_norm(trace, start_index):
            window = jax.lax.dynamic_slice_in_dim(
                trace, start_index, window_steps + 1, axis=0
            )
            changes = jnp.diff(window)
            return jnp.sqrt(jnp.sum(changes**2))

        flat_traces = traces.reshape((-1, traces.shape[-1]))
        norms = jax.vmap(window_norm)(flat_traces, start_indices.reshape(-1))
        per_state_norms.append(norms.reshape(start_indices.shape))
    protocol_penalty = jnp.mean(jnp.stack(per_state_norms, axis=-1), axis=-1)
    return jnp.mean(protocol_penalty, axis=1)


def loss_fn(model_output, data, *, equilibration_penalty_weight=0.0):
    """Combine release RMSE with a weighted state-equilibration penalty.

    ``equilibration_penalty_weight`` is configured through scoring.loss_kwargs.
    A zero weight preserves compatibility with output/data that lack states or
    equilibration metadata.
    """
    rmse = release_rmse(model_output, data)
    if equilibration_penalty_weight == 0.0:
        return rmse
    return rmse + equilibration_penalty_weight * equilibration_penalty(
        model_output, data
    )


def _read_bm_parameters(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["name", "value"]:
            raise ValueError(
                f"Expected columns 'name,value' in {path}, got {reader.fieldnames}"
            )
        for row in reader:
            name = row["name"].strip()
            if name in values:
                raise ValueError(f"Duplicate parameter {name!r} in {path}")
            value = float(row["value"])
            if not np.isfinite(value):
                raise ValueError(f"Parameter {name!r} is not finite in {path}")
            values[name] = value
    return values
