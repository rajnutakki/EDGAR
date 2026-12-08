# ruff: noqa: E402
"""Compare warmed penalty losses using the project's configured JAX backend.

Run from the repository root with ``uv run python
projects/synaptic_transmission/benchmark/equilibration_weight/benchmark_penalty.py``.
Compilation and data transfer are excluded from the reported median timings.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import runpy
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from edgar.io.config import Config
from edgar.io.task_spec import TaskSpec
from edgar.jax.utils import configure_jax_backend
from projects.synaptic_transmission.benchmark.equilibration_weight.score_weight_grid import (
    BM_INITIAL_PARAMS,
)


@partial(jax.jit, static_argnames=("model_fn",))
def apply_dense(model_fn, data, params):
    """Original unsplit rollout, retaining state traces for the dense penalty."""

    def per_sample(stim_s, params_s):
        initial = model_fn.INITIAL_STATE(params_s)

        def per_protocol(stim):
            def step(carry, stimulus):
                state, release = carry
                state, release = model_fn(
                    state, {"stim_prev": stimulus, "release_prev": release}, params_s
                )
                return (state, release), {**state, "release": release}

            _, output = jax.lax.scan(
                step, (initial, jnp.zeros((), dtype=stim.dtype)), stim
            )
            return output

        return jax.vmap(per_protocol)(stim_s)

    return jax.vmap(per_sample)(data["stim"], params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    project = REPO_ROOT / "projects" / "synaptic_transmission"
    spec = TaskSpec.from_config(Config.from_yaml(project / "config.yaml"))
    configure_jax_backend(spec.scoring["jax_backend"])
    loader = runpy.run_path(str(project / "data_loader" / "load_data.py"))
    discovery, validation, _ = loader["load_data"](
        data_path=spec.io["data_path"],
        **{**spec.project_params, "train_on_all_data": True},
    )
    print("model,split,variant,device,median_ms,loss", flush=True)
    for seed in spec.seed_programs:
        namespace = {}
        exec(seed.code.model, namespace)
        model = namespace["model"]
        model.INITIAL_STATE = namespace["initial_state"]
        params = {
            key: jnp.array([value])
            for key, value in BM_INITIAL_PARAMS[seed.name].items()
        }
        for split, dataset in (("discover", discovery[0]), ("validate", validation[0])):
            data = jax.tree_util.tree_map(jnp.asarray, dataset)
            reference = None
            cases = (
                ("no_penalty", apply_dense, 0.0, data),
                ("dense", apply_dense, 1.0, data),
                (
                    "online",
                    loader["apply_model"],
                    1.0,
                    {
                        key: value
                        for key, value in data.items()
                        if key != "_protocol_stim"
                    },
                ),
                ("split", loader["apply_model"], 1.0, data),
            )
            for name, apply, weight, inputs in cases:

                def scalar_loss(parameters, split_data):
                    return jnp.mean(
                        loader["loss_fn"](
                            apply(model, split_data, parameters),
                            split_data,
                            equilibration_penalty_weight=weight,
                        )
                    )

                compiled = jax.jit(scalar_loss).lower(params, inputs).compile()
                value = float(compiled(params, inputs).block_until_ready())
                if name == "dense":
                    reference = value
                if weight and reference is not None:
                    np.testing.assert_allclose(value, reference, rtol=1e-5, atol=1e-6)
                durations = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    compiled(params, inputs).block_until_ready()
                    durations.append(time.perf_counter() - start)
                print(
                    f"{seed.name},{split},{name},{data['stim'].device},"
                    f"{np.median(durations) * 1000:.3f},{value:.9g}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
