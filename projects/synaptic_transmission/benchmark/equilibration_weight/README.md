# Equilibration-weight calibration

Run both scripts from the EDGAR repository root:

```bash
uv run python projects/synaptic_transmission/benchmark/equilibration_weight/score_weight_grid.py
uv run python projects/synaptic_transmission/benchmark/equilibration_weight/plot_weight_grid.py
```

The scoring script fits both seed models independently on all discovery
protocols and all validation protocols for each weight in
`(0, 1, 10, 100, 1000, 10000)`. Every fit starts from the same BM parameter
initialization. Discovery and validation each optimize their own parameters;
validation is not held out in this experiment. The parameter-count penalty is
disabled so the scored objective is release RMSE plus the weighted state-drift
penalty. The final scored programs are saved together to
`scored_seed_weight_grid.jsonl`.

The plotting script reloads the population and writes `plots/` containing:

- `equilibration_by_weight.png`: one row per weight and four model/split
  columns, showing each state over the final 500 ms and annotating the raw
  (unweighted) equilibration penalty.
- `protocol_fits_discover.png` and `protocol_fits_validate.png`: per-protocol
  fits and residuals with all weights overlaid; each model panel reports mean
  protocol RMSD for every weight.
- `rmsd_vs_equilibration_penalty.png`: discovery and validation trade-off curves
  for each model. The lower-left region is preferable; use the elbow to choose
  a weight that meaningfully reduces drift without an excessive RMSD cost.
- `metrics.csv`: protocol RMSDs, mean protocol RMSD, unweighted and weighted
  penalties, and total objective for every model/weight/split.

The pilot grid is logarithmic after zero and is intended to locate the range
where the penalty begins to affect fits. Refine the grid around the observed
trade-off elbow before choosing a production weight.
