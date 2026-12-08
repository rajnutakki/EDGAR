from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _load_synaptic_functions():
    source = Path("projects/synaptic_transmission/data_loader/load_data.py").read_text()
    namespace = {}
    exec(source, namespace)
    return (
        namespace["release_rmse"],
        namespace["equilibration_penalty"],
        namespace["loss_fn"],
    )


def _load_equilibration_window_steps():
    source = Path("projects/synaptic_transmission/data_loader/load_data.py").read_text()
    namespace = {}
    exec(source, namespace)
    return int(namespace["EQUILIBRATION_WINDOW_MS"] / namespace["DT"])


def test_equilibration_penalty_averages_statewise_temporal_norms_and_jits():
    _, penalty_fn, _ = _load_synaptic_functions()
    window_steps = _load_equilibration_window_steps()
    n_steps = window_steps + 1
    ramp = jnp.arange(n_steps, dtype=jnp.float32)[None, None, :]
    output = {
        "release": jnp.zeros_like(ramp),
        "time": jnp.zeros_like(ramp),
        "ramp": ramp,
        "constant": jnp.ones_like(ramp),
    }
    data = {"_equilibration_time": jnp.array([[n_steps * 0.1]])}

    # The final window contains unit changes in ramp and none in constant.
    expected = np.sqrt(window_steps) / 2.0
    np.testing.assert_allclose(penalty_fn(output, data), [expected], rtol=1e-5)
    np.testing.assert_allclose(jax.jit(penalty_fn)(output, data), [expected], rtol=1e-5)


def test_synaptic_loss_combines_rmse_and_weighted_equilibration_penalty_under_jit():
    _, _, loss_fn = _load_synaptic_functions()
    window_steps = _load_equilibration_window_steps()
    n_steps = window_steps + 2
    state = jnp.zeros((1, 1, n_steps)).at[0, 0, window_steps:].set(3.0)
    output = {
        "release": jnp.array([[[1.0, 1.0]]]),
        "state": state,
    }
    data = {
        "release": jnp.zeros((1, 1, 2)),
        "_observation_index": jnp.array([[[0, 1]]]),
        "_equilibration_time": jnp.array([[(window_steps + 1) * 0.1]]),
    }
    # RMSE = 1; the final-window state increment is 3, hence weighted penalty is 6.
    compiled_loss = jax.jit(
        lambda model_output, split: loss_fn(
            model_output, split, equilibration_penalty_weight=2.0
        )
    )
    np.testing.assert_allclose(compiled_loss(output, data), [7.0])


def test_zero_weight_preserves_release_rmse_without_equilibration_metadata():
    rmse_fn, _, loss_fn = _load_synaptic_functions()
    output = {"release": jnp.array([[[2.0, 4.0]]])}
    data = {
        "release": jnp.zeros((1, 1, 2)),
        "_observation_index": jnp.array([[[0, 1]]]),
    }
    np.testing.assert_allclose(loss_fn(output, data), rmse_fn(output, data))


def test_online_penalty_matches_dense_traces_and_preserves_plotting_outputs():
    namespace = {}
    exec(
        Path("projects/synaptic_transmission/data_loader/load_data.py").read_text(),
        namespace,
    )

    def model(state, inputs, params):
        return {
            "x": state["x"] * params["decay"] + inputs["stim_prev"],
            "y": state["y"] + 0.25,
        }, state["x"]

    model.INITIAL_STATE = lambda params: {"x": jnp.array(2.0), "y": jnp.array(0.0)}
    window_steps = _load_equilibration_window_steps()
    n_steps = window_steps + 2
    data = {
        "stim": jnp.ones((2, 2, n_steps)),
        "_equilibration_time": jnp.array([[20.0, 30.0], [10.0, 0.0]]),
    }
    params = {"decay": jnp.array([0.9, 0.99])}
    output = namespace["apply_model"](model, data, params)
    assert output["x"].shape == (2, 2, n_steps)
    assert output["time"].shape == (2, 2, n_steps)
    dense = {key: value for key, value in output.items() if not key.startswith("_")}
    penalty = namespace["equilibration_penalty"]
    np.testing.assert_allclose(penalty(output, data), penalty(dense, data), rtol=1e-5)


@pytest.mark.parametrize("window_offset", [1, 101, 300])
def test_split_scans_match_unsplit_rollout_at_window_boundaries(window_offset):
    namespace = {}
    exec(
        Path("projects/synaptic_transmission/data_loader/load_data.py").read_text(),
        namespace,
    )

    def model(state, inputs, params):
        x = state["x"] * params["decay"] + inputs["stim_prev"]
        return {"x": x, "y": state["y"] + x}, x + inputs["release_prev"] * 0.1

    model.INITIAL_STATE = lambda params: {"x": jnp.array(2.0), "y": jnp.array(0.0)}
    window_steps = _load_equilibration_window_steps()
    equilibration_steps = window_steps + window_offset
    # Nonzero changes at both boundaries expose off-by-one errors and lost carry.
    stim = jnp.ones((2, 2, equilibration_steps + 1))
    stim = stim.at[:, :, equilibration_steps - 101].set(4.0)
    stim = stim.at[:, :, equilibration_steps].set(7.0)
    data = {
        "stim": stim,
        "_equilibration_time": jnp.full((2, 2), equilibration_steps * 0.1),
    }
    params = {"decay": jnp.array([0.9, 0.99])}
    apply = namespace["apply_model"]
    unsplit = apply(model, data, params)
    split_data = {**data, "_protocol_stim": stim[:, :, equilibration_steps:]}
    split = apply(model, split_data, params)
    for name in ("x", "y", "release", "time", "_equilibration_penalty"):
        np.testing.assert_allclose(split[name], unsplit[name], rtol=1e-5, atol=1e-5)
    dense = {key: value for key, value in split.items() if not key.startswith("_")}
    penalty = namespace["equilibration_penalty"]
    np.testing.assert_allclose(
        penalty(split, split_data), penalty(dense, data), rtol=1e-5
    )


def test_loader_protocol_grid_is_a_view_after_equilibration():
    namespace = {}
    exec(
        Path("projects/synaptic_transmission/data_loader/load_data.py").read_text(),
        namespace,
    )
    npz = {"d__time_ms": np.array([0.0, 1.0]), "d__release_sv": np.zeros(2)}
    data = namespace["_make_split"](npz, (("d",),), 20.0)
    assert data["_protocol_stim"].shape == (1, 1, 11)
    assert np.shares_memory(data["stim"], data["_protocol_stim"])
    np.testing.assert_array_equal(data["_protocol_stim"], data["stim"][:, :, 200:])
