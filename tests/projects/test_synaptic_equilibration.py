from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def _load_synaptic_functions():
    source = Path(
        "projects/synaptic_transmission/data_loader/load_data.py"
    ).read_text()
    namespace = {}
    exec(source, namespace)
    return namespace["release_rmse"], namespace["equilibration_penalty"], namespace["loss_fn"]


def test_equilibration_penalty_averages_statewise_temporal_norms_and_jits():
    _, penalty_fn, _ = _load_synaptic_functions()
    n_steps = 6001
    ramp = jnp.arange(n_steps, dtype=jnp.float32)[None, None, :]
    output = {
        "release": jnp.zeros_like(ramp),
        "time": jnp.zeros_like(ramp),
        "ramp": ramp,
        "constant": jnp.ones_like(ramp),
    }
    data = {"_equilibration_time": jnp.array([[600.0]])}

    # The last 500 ms contain 5000 unit changes in ramp and none in constant.
    expected = np.sqrt(5000.0) / 2.0
    np.testing.assert_allclose(penalty_fn(output, data), [expected], rtol=1e-5)
    np.testing.assert_allclose(jax.jit(penalty_fn)(output, data), [expected], rtol=1e-5)


def test_synaptic_loss_combines_rmse_and_weighted_equilibration_penalty_under_jit():
    _, _, loss_fn = _load_synaptic_functions()
    n_steps = 5002
    state = jnp.zeros((1, 1, n_steps)).at[0, 0, 5000:].set(3.0)
    output = {
        "release": jnp.array([[[1.0, 1.0]]]),
        "state": state,
    }
    data = {
        "release": jnp.zeros((1, 1, 2)),
        "_observation_index": jnp.array([[[0, 1]]]),
        "_equilibration_time": jnp.array([[500.1]]),
    }
    # RMSE = 1; state increment is 3, hence weighted penalty is 6.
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
