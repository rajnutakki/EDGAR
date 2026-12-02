"""Fit synaptic seed models across equilibration-penalty weights.

Both discovery and validation fits use all protocols in their respective split.
Each weight starts from the same Brown--McSweeney (BM) parameter values.

Run from the EDGAR repository root::

    uv run python projects/synaptic_transmission/benchmark/equilibration_weight/score_weight_grid.py
"""

from __future__ import annotations

import copy
import os
from functools import partial
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from edgar.evolution.island import seed
from edgar.evolution.population import Population
from edgar.io.config import Config
from edgar.io.task_spec import TaskSpec
from edgar.scoring.scoring import score


if not hasattr(sys.modules["__main__"], "__spec__"):
    sys.modules["__main__"].__spec__ = None
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
_xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_enable_command_buffer=" not in _xla_flags:
    os.environ["XLA_FLAGS"] = (_xla_flags + " --xla_gpu_enable_command_buffer=").strip()


# Broad pilot grid; refine around the knee once raw penalty and RMSD results
# have been inspected. At lambda=0 this reproduces the unregularized objective.
LAMBDA_WEIGHTS = (0.0, 1.0, 10.0, 100.0, 1_000.0, 10_000.0)

# BM parameter values used by the all-protocol benchmark. They are only starting
# points: EDGAR optimizes them separately on discovery and validation.
BM_INITIAL_PARAMS = {
    "Seed Model 1": {
        "b1": 0.00015,
        "b2": 0.00019140139784140864,
        "b3": 1.0 / 118.33495642651421,
        "Pf": 0.60664,
        "k": 0.20038637436422668,
        "k_1": 0.1860039250203428,
        "deltaca": 0.11,
        "cadecay": 1.0 / 116.52817027474333,
        "k2rest": 0.00014875597822152118,
        "k1rest": 0.00032624202062434113,
        "s1": 0.21322292816718605,
        "s2": 0.27017779913569284,
        "Ntotal": 15.476852893275668,
    },
    "Seed Model 2": {
        "N": 10.0,
        "Pf": 0.6950701929254145,
        "b2": 0.001130178183884166,
        "b3": 1.0 / 117.81564702889705,
        "k": 0.3223257280835879,
        "NRPoverN": 0.8,
        "k5": 0.0055,
        "deltaca": 0.11,
        "cadecay": 1.0 / 81.54213120496294,
        "k2rest": 0.0009991060191814056,
        "k1rest": 0.007950710389901985,
        "s1": 0.20330645550888612,
        "s2": 0.0910012824846639,
    },
}

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_POPULATION = OUTPUT_DIR / "scored_seed_weight_grid.jsonl"


def _fixed_bm_estimator(params: dict[str, float]) -> str:
    lines = [f"        {name!r}: {value!r}," for name, value in params.items()]
    return "def parameter_estimator(data):\n    return {\n" + "\n".join(lines) + "\n    }\n"


def _make_programs(seed_programs, weight: float):
    programs = []
    for original in seed_programs:
        initial = BM_INITIAL_PARAMS[original.name]
        if set(initial) != set(original.default_params):
            raise ValueError(
                f"BM parameter names for {original.name} do not match model defaults"
            )
        program = copy.deepcopy(original)
        program.name = f"{original.name} | BM init | lambda={weight:g}"
        # Seed models are already written in JAX-compatible NumPy syntax.
        program.code.model_jax = program.code.model
        program.code.param_est = _fixed_bm_estimator(initial)
        programs.append(program)
    return programs


def main() -> None:
    project_dir = REPO_ROOT / "projects" / "synaptic_transmission"
    spec = TaskSpec.from_config(Config.from_yaml(project_dir / "config.yaml"))
    all_protocol_params = {**spec.project_params, "train_on_all_data": True}
    discovery, validation, _ = spec.load_data_fn(
        data_path=spec.io["data_path"], **all_protocol_params
    )

    scoring_config = copy.deepcopy(spec.scoring)
    scoring_config["param_penalty_weight"] = 0.0
    scoring_config["max_workers"] = 2
    scoring_config["timeout_s"] = 3600.0
    combined = Population()

    for weight in LAMBDA_WEIGHTS:
        print(f"\nScoring lambda={weight:g}")
        current = Population()
        islands = seed(current, _make_programs(spec.seed_programs, weight), n_islands=1)
        weighted_loss = partial(
            spec.loss_fn, equilibration_penalty_weight=float(weight)
        )
        score(
            current,
            discovery,
            None,
            scoring_config,
            weighted_loss,
            split="discover",
            apply_model_fn=spec.apply_model_fn,
        )
        current.prepare_validation_scoring(islands)
        score(
            current,
            validation,
            None,
            scoring_config,
            weighted_loss,
            split="validate",
            apply_model_fn=spec.apply_model_fn,
        )
        for program in current:
            print(
                f"  {program.name}: discover={program.program_losses.discover.final:.8g}, "
                f"validate={program.program_losses.validate.final:.8g}"
            )
            combined.add(program)

    combined.save(OUTPUT_POPULATION)
    print(f"Saved {len(combined)} scored programs to {OUTPUT_POPULATION}")


if __name__ == "__main__":
    main()
