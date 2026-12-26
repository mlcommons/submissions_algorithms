# Evaluation-overhead study

Exploratory analysis for
[algorithmic-efficiency #858](https://github.com/mlcommons/algorithmic-efficiency/issues/858).
This does not change benchmark scoring, targets, or evaluation intervals.
See [FINDINGS.md](FINDINGS.md) for the initial snapshot.

From the repository root:

```bash
uv sync --locked --extra dev
uv run --locked python -m artifacts.evaluation_overhead.analyze \
  --log-root logs/self_tuning \
  --targets scoring/workload_targets.json \
  --output-dir scoring_results_eval_overhead
uv run --locked pytest artifacts/evaluation_overhead/test_analyze.py
```

The output directory must be absent or empty; the command will not overwrite
existing results. `--log-root` must have the layout
`submission/study_*/<workload>_<framework>/trial_*/eval_measurements.csv`.
Use a targets file appropriate to the logs; a version label alone is not
verification of the logs' provenance.

Outputs:

- `trials.csv`: one row per usable recorded trial, including the submission,
  study, workload, framework, GPU count, and source path.
- `overhead_summary.csv` and `overhead_by_submission.csv`: trial-weighted
  medians and quartiles by workload/framework and by submission respectively.
- `overhead_summary.png`: trial medians with interquartile ranges; the ranges
  are descriptive, not confidence intervals.
- `thinning_trials.csv`, `thinning_summary.csv`, and
  `thinning_by_submission.csv`: retrospective thinning results for target-reaching
  trials, with counts of detections and censored observations.
- `audit.csv`: paths rejected for an unsupported layout, missing workload, or
  invalid timing. Metadata-target mismatches retain their timing results but
  are excluded from the target analysis.
- `metadata.json` and `input_hashes.json`: counts, targets hash, and SHA-256
  hashes of the input measurements and metadata.

## Interpretation

Measured overhead is the last recorded `accumulated_eval_time` divided by
`total_duration` at that same evaluation. It includes the initial evaluation
and startup effects, and does not cover any unlogged time after that point.
The training score uses `accumulated_submission_time`; evaluation overhead is
wall-clock consumption, not necessarily charged to the benchmark score.
Each trial has equal weight; correlated studies and related optimizer variants
are not independent samples.

The sensitivity experiment keeps the first evaluation and every second or
fourth **recorded** evaluation. For a trial whose logged validation metric
reaches its matching target, it compares the first logged crossing to the
first retained observation that also reaches the target. The delay is in
recorded submission seconds. If there is no later retained crossing in the
log, the result is **censored**, not a failure or an infinite delay. Metrics
that are missing or non-finite, and recorded targets that do not match the
selected configuration, are excluded from crossing analysis.

The removed-evaluation fraction is the sum of observed per-evaluation
increments removed by thinning divided by observed evaluation time, over the
original log horizon. It is not measured wall-clock savings. The counterfactual
does not extend truncated runs, interpolate metrics, reproduce a new
wall-clock schedule, account for altered trajectories or stopping, or model
evaluation cost under different conditions. Median delays exclude censored
trials and can be severely biased downward. This analysis is not an official
leaderboard score, an estimate of true continuous-time target crossing, or
evidence that a new evaluation interval is safe.
