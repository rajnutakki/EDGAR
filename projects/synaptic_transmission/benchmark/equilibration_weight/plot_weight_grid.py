# ruff: noqa: E402
"""Plot state equilibration and protocol fits for the lambda-weight grid.

The equilibration figure has one row per weight and four columns: model 1
discovery/validation and model 2 discovery/validation. Fit figures overlay all
weights on the same protocol axes. A trade-off plot summarizes mean protocol
RMSD against the unweighted state-drift penalty.

Run from the EDGAR repository root::

    uv run python projects/synaptic_transmission/benchmark/equilibration_weight/plot_weight_grid.py
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from edgar.evolution.population import Population
from edgar.io.config import Config
from edgar.io.task_spec import TaskSpec

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))


HERE = Path(__file__).resolve().parent
POPULATION_PATH = HERE / "scored_seed_weight_grid.jsonl"
OUTPUT_DIR = HERE / "plots"
MODEL_NAMES = ("Seed Model 1", "Seed Model 2")
WEIGHT_PATTERN = re.compile(r"lambda=([0-9.eE+-]+)$")


def _load_project_helpers(project_dir: Path):
    source = (project_dir / "data_loader" / "load_data.py").read_text()
    namespace: dict = {}
    exec(source, namespace)
    return namespace["release_rmse"], namespace["equilibration_penalty"]


def _program_weight(program) -> float:
    match = WEIGHT_PATTERN.search(program.name or "")
    if match is None:
        raise ValueError(
            f"Cannot read lambda weight from program name {program.name!r}"
        )
    return float(match.group(1))


def _params_for(program, split: str) -> dict:
    params = program.params if split == "discover" else program.params_validate
    if params is None:
        raise ValueError(f"{program.name} has no optimized {split} parameters")
    return {key: jnp.asarray(value, dtype=jnp.float64) for key, value in params.items()}


def _protocol_rmsds(output, data) -> list[float]:
    prediction = np.asarray(output["release"], dtype=np.float64)
    target = np.asarray(data["release"], dtype=np.float64)
    indices = np.asarray(data["_observation_index"])
    rmsds = []
    for protocol_index in range(target.shape[1]):
        index = indices[0, protocol_index]
        valid = (index >= 0) & np.isfinite(target[0, protocol_index])
        predicted = prediction[0, protocol_index, index[valid]]
        observed = target[0, protocol_index, valid]
        rmsds.append(float(np.sqrt(np.mean((predicted - observed) ** 2))))
    return rmsds


def _run_rollouts(spec, population, split_data, release_rmse, penalty_fn):
    records = {}
    for program in population:
        model_fn = program.compile_model()
        weight = _program_weight(program)
        model_name = next(
            (name for name in MODEL_NAMES if (program.name or "").startswith(name)),
            None,
        )
        if model_name is None:
            raise ValueError(f"Unrecognized seed model in {program.name!r}")
        for split in ("discover", "validate"):
            data = split_data[split]
            output = spec.apply_model_fn(model_fn, data, _params_for(program, split))
            protocol_rmsds = _protocol_rmsds(output, data)
            raw_penalty = float(np.asarray(penalty_fn(output, data)).reshape(-1)[0])
            mean_rmsd = float(np.mean(protocol_rmsds))
            record = {
                "program": program,
                "model": model_name,
                "weight": weight,
                "split": split,
                "data": data,
                "output": output,
                "protocol_rmsds": protocol_rmsds,
                "mean_rmsd": mean_rmsd,
                "raw_penalty": raw_penalty,
                "rmse_helper": float(
                    np.asarray(release_rmse(output, data)).reshape(-1)[0]
                ),
            }
            records[(model_name, split, weight)] = record
    return records


def _plot_equilibration(records, dt: float) -> None:
    weights = sorted({key[2] for key in records})
    fig, axes = plt.subplots(
        len(weights),
        4,
        squeeze=False,
        figsize=(18, max(3.0 * len(weights), 5.0)),
        sharex=True,
        layout="constrained",
    )
    columns = (
        (MODEL_NAMES[0], "discover"),
        (MODEL_NAMES[0], "validate"),
        (MODEL_NAMES[1], "discover"),
        (MODEL_NAMES[1], "validate"),
    )
    state_colors: dict[str, object] = {}
    cmap = plt.get_cmap("tab10")
    for row, weight in enumerate(weights):
        for column, (model_name, split) in enumerate(columns):
            record = records[(model_name, split, weight)]
            axis = axes[row, column]
            output = record["output"]
            data = record["data"]
            eq_ms = float(np.asarray(data["_equilibration_time"])[0, 0])
            eq_steps = int(round(eq_ms / dt))
            start, stop = 0, eq_steps
            time_ms = (np.arange(eq_steps) + 1) * dt - eq_ms
            for key in output:
                if key in {"release", "time", "_equilibration_penalty"}:
                    continue
                if key not in state_colors:
                    state_colors[key] = cmap(len(state_colors) % 10)
                trace = np.asarray(output[key])[0, 0, start:stop]
                axis.plot(time_ms, trace, color=state_colors[key], lw=1.1, label=key)
            axis.text(
                0.98,
                0.96,
                f"λ={weight:g}\nraw penalty={record['raw_penalty']:.4g}",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize="small",
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )
            if row == 0:
                axis.set_title(f"{model_name} · {split}")
            if column == 0:
                axis.set_ylabel(f"λ={weight:g}\nState value")
            if row == len(weights) - 1:
                axis.set_xlabel("Time before first stimulus (ms)")
            axis.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="outside lower center", ncols=min(6, len(labels))
        )
    fig.suptitle("Full unstimulated equilibration period")
    fig.savefig(OUTPUT_DIR / "equilibration_by_weight.png", dpi=180)
    plt.close(fig)


def _plot_fits(records, split: str) -> None:
    weights = sorted({key[2] for key in records if key[1] == split})
    sample_data = records[(MODEL_NAMES[0], split, weights[0])]["data"]
    n_protocols = np.asarray(sample_data["release"]).shape[1]
    fig, axes = plt.subplots(
        4,
        n_protocols,
        squeeze=False,
        figsize=(4.1 * n_protocols, 10),
        sharex="col",
        gridspec_kw={"height_ratios": [3, 1, 3, 1]},
        layout="constrained",
    )
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(weights)))
    for model_index, model_name in enumerate(MODEL_NAMES):
        fit_row, residual_row = 2 * model_index, 2 * model_index + 1
        for protocol_index in range(n_protocols):
            fit_axis = axes[fit_row, protocol_index]
            residual_axis = axes[residual_row, protocol_index]
            first_record = records[(model_name, split, weights[0])]
            data = first_record["data"]
            time = np.asarray(data["time"])[0, protocol_index]
            target = np.asarray(data["release"])[0, protocol_index]
            indices = np.asarray(data["_observation_index"])[0, protocol_index]
            valid = (indices >= 0) & np.isfinite(target) & np.isfinite(time)
            obs_time, observed = time[valid], target[valid]
            fit_axis.plot(
                obs_time, observed, "kx-", ms=4, lw=0.9, label="Data", zorder=5
            )
            for color, weight in zip(colors, weights, strict=True):
                record = records[(model_name, split, weight)]
                dense = np.asarray(record["output"]["release"])[0, protocol_index]
                predicted = dense[indices[valid].astype(int)]
                fit_axis.plot(
                    obs_time,
                    predicted,
                    "o-",
                    color=color,
                    ms=3,
                    lw=1.0,
                    label=f"λ={weight:g}",
                )
                residual_axis.plot(
                    obs_time, predicted - observed, "o-", color=color, ms=2.5, lw=0.9
                )
            residual_axis.axhline(0.0, color="0.4", ls="--", lw=0.7)
            fit_axis.set_title(f"Dataset {protocol_index + 1}")
            fit_axis.grid(alpha=0.2)
            residual_axis.grid(alpha=0.2)
            residual_axis.set_xlabel("Time from first stimulus (ms)")
            if protocol_index == 0:
                fit_axis.set_ylabel(f"{model_name}\nRelease (SV)")
                residual_axis.set_ylabel("Residual")
                summary = "Mean protocol RMSD\n" + "\n".join(
                    f"λ={weight:g}: {records[(model_name, split, weight)]['mean_rmsd']:.4g}"
                    for weight in weights
                )
                fit_axis.text(
                    0.02,
                    0.98,
                    summary,
                    transform=fit_axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize="x-small",
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(7, len(labels)))
    fig.suptitle(f"All-protocol fits across equilibration weights · {split}")
    fig.savefig(OUTPUT_DIR / f"protocol_fits_{split}.png", dpi=180)
    plt.close(fig)


def _plot_tradeoff(records) -> None:
    weights = sorted({key[2] for key in records})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    markers = {"discover": "o", "validate": "s"}
    for axis, model_name in zip(axes, MODEL_NAMES, strict=True):
        for split, color in (("discover", "#0072B2"), ("validate", "#D55E00")):
            x = [
                records[(model_name, split, weight)]["raw_penalty"]
                for weight in weights
            ]
            y = [
                records[(model_name, split, weight)]["mean_rmsd"] for weight in weights
            ]
            axis.plot(x, y, color=color, marker=markers[split], label=split)
            for weight, penalty, rmsd in zip(weights, x, y, strict=True):
                axis.annotate(
                    f"λ={weight:g}",
                    (penalty, rmsd),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize="x-small",
                )
        axis.set_xscale("symlog", linthresh=1e-5)
        axis.set_title(model_name)
        axis.set_xlabel("Unweighted equilibration penalty (lower is better)")
        axis.set_ylabel("Mean protocol RMSD (lower is better)")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Equilibration–fit trade-off (independent all-protocol fits)")
    fig.savefig(OUTPUT_DIR / "rmsd_vs_equilibration_penalty.png", dpi=180)
    plt.close(fig)


def main() -> None:
    if not POPULATION_PATH.exists():
        raise FileNotFoundError(
            f"Missing {POPULATION_PATH}; run score_weight_grid.py first"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    project_dir = REPO_ROOT / "projects" / "synaptic_transmission"
    spec = TaskSpec.from_config(Config.from_yaml(project_dir / "config.yaml"))
    project_params = {**spec.project_params, "train_on_all_data": True}
    discovery, validation, _ = spec.load_data_fn(
        data_path=spec.io["data_path"], **project_params
    )
    data = {"discover": discovery[1], "validate": validation[1]}
    release_rmse, penalty_fn = _load_project_helpers(project_dir)
    population = Population.load(str(POPULATION_PATH))
    records = _run_rollouts(spec, population, data, release_rmse, penalty_fn)

    dt = float(spec.load_data_fn.__globals__.get("DT", 0.1))
    _plot_equilibration(records, dt)
    _plot_fits(records, "discover")
    _plot_fits(records, "validate")
    _plot_tradeoff(records)

    metrics_path = OUTPUT_DIR / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "program",
                "model",
                "lambda",
                "split",
                "dataset",
                "protocol_rmsd",
                "mean_protocol_rmsd",
                "unweighted_penalty",
                "weighted_penalty",
                "total_objective",
            ),
        )
        writer.writeheader()
        for record in records.values():
            for index, rmsd in enumerate(record["protocol_rmsds"], start=1):
                writer.writerow(
                    {
                        "program": record["program"].name,
                        "model": record["model"],
                        "lambda": record["weight"],
                        "split": record["split"],
                        "dataset": f"dataset_{index:02d}",
                        "protocol_rmsd": rmsd,
                        "mean_protocol_rmsd": record["mean_rmsd"],
                        "unweighted_penalty": record["raw_penalty"],
                        "weighted_penalty": record["weight"] * record["raw_penalty"],
                        "total_objective": record["mean_rmsd"]
                        + record["weight"] * record["raw_penalty"],
                    }
                )
    print(f"Wrote plots and metrics to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
