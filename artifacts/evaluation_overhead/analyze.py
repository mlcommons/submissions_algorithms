"""Measure logged evaluation overhead and retrospective evaluation thinning."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scoring.config import DEFAULT_TARGETS_PATH, WorkloadConfig


TIMES = (
  'accumulated_eval_time',
  'accumulated_submission_time',
  'total_duration',
)


def analyze_trial(frame, target, metric, is_minimized, factors):
  """Analyze one trial in recorded order, or raise for invalid timing data."""
  missing = set(TIMES) - set(frame.columns)
  if missing or frame.empty:
    raise ValueError(f'missing timing columns or empty file: {sorted(missing)}')
  times = frame.loc[:, TIMES].apply(pd.to_numeric, errors='coerce')
  if not np.isfinite(times.to_numpy()).all():
    raise ValueError('non-finite timing data')
  if (times < 0).any().any() or (times.diff().iloc[1:] < -1e-6).any().any():
    raise ValueError('negative or non-monotonic timing data')
  last = times.iloc[-1]
  if last.total_duration <= 0:
    raise ValueError('non-positive recorded duration')
  if (times.accumulated_eval_time > times.total_duration + 1e-6).any():
    raise ValueError('evaluation time exceeds recorded duration')

  increments = times.accumulated_eval_time.diff()
  increments.iloc[0] = times.accumulated_eval_time.iloc[0]
  trial = {
    'n_evaluations': len(frame),
    'submission_time_sec': last.accumulated_submission_time,
    'evaluation_time_sec': last.accumulated_eval_time,
    'observed_duration_sec': last.total_duration,
    'evaluation_fraction': last.accumulated_eval_time / last.total_duration,
    'target_status': 'not_checked',
  }
  scenarios = []
  # An unknown target or incomplete metrics cannot establish target crossing.
  if target is None or metric not in frame:
    trial['target_status'] = 'target_or_metric_unavailable'
    return trial, scenarios
  values = pd.to_numeric(frame[metric], errors='coerce').to_numpy()
  if not np.isfinite(values).all():
    trial['target_status'] = 'nonfinite_metric'
    return trial, scenarios
  reaches = values <= target if is_minimized else values >= target
  reached = np.flatnonzero(reaches)
  if not len(reached):
    trial['target_status'] = 'not_observed'
    return trial, scenarios
  first = int(reached[0])
  trial['target_status'] = 'observed'
  # Retain the first evaluation, then every kth recorded evaluation.
  # This is an observation-thinning sensitivity analysis, not a new run.
  for factor in factors:
    indices = np.arange(0, len(frame), factor)
    detected = indices[(indices >= first) & reaches[indices]]
    next_index = int(detected[0]) if len(detected) else None
    retained = np.zeros(len(frame), dtype=bool)
    retained[indices] = True
    scenarios.append(
      {
        'factor': factor,
        'first_target_index': first,
        'retained_target_index': next_index,
        'detection_status': 'observed'
        if next_index is not None
        else 'censored',
        'detection_delay_submission_sec': (
          float(
            times.accumulated_submission_time.iloc[next_index]
            - times.accumulated_submission_time.iloc[first]
          )
          if next_index is not None
          else None
        ),
        'n_retained_evaluations': int(retained.sum()),
        'removed_evaluation_time_sec': float(increments[~retained].sum()),
        'removed_evaluation_fraction': float(
          increments[~retained].sum() / last.accumulated_eval_time
        )
        if last.accumulated_eval_time > 0
        else None,
      }
    )
  return trial, scenarios


def load_metadata(path):
  metadata_path = path.parent / 'meta_data_0.json'
  if not metadata_path.exists():
    return {}
  with metadata_path.open() as stream:
    return json.load(stream)


def collect(root, config, factors):
  """Read the standard submission/study/workload/trial layout with auditing."""
  records, scenarios, audit = [], [], []
  for path in sorted(root.rglob('eval_measurements.csv')):
    relative = path.relative_to(root)
    parts = relative.parts
    if (
      len(parts) != 5
      or not parts[1].startswith('study_')
      or not parts[3].startswith('trial_')
    ):
      audit.append(
        {'path': str(relative), 'reason': 'unexpected directory layout'}
      )
      continue
    submission, study, workload_framework, trial_name, _ = parts
    if workload_framework.endswith('_pytorch'):
      workload, framework = workload_framework[:-8], 'pytorch'
    elif workload_framework.endswith('_jax'):
      workload, framework = workload_framework[:-4], 'jax'
    else:
      audit.append(
        {'path': str(relative), 'reason': 'unknown framework suffix'}
      )
      continue
    if workload not in config.workloads:
      audit.append(
        {'path': str(relative), 'reason': 'workload absent from targets'}
      )
      continue
    ident = {
      'submission': submission,
      'study': study,
      'workload': workload,
      'framework': framework,
      'trial': trial_name,
      'source': str(relative),
    }
    try:
      meta = load_metadata(path)
      target_spec = config.workloads[workload]
      recorded_target = meta.get('workload.validation_target_value')
      recorded_metric = meta.get('workload.target_metric_name')
      compatible = (
        isinstance(recorded_target, (float, int))
        and np.isclose(
          recorded_target,
          target_spec.validation_target_value,
          rtol=0,
          atol=1e-9,
        )
        and recorded_metric == target_spec.target_metric_name
      )
      frame = pd.read_csv(path)
      trial, trial_scenarios = analyze_trial(
        frame,
        target_spec.validation_target_value if compatible else None,
        f'validation/{target_spec.target_metric_name}',
        target_spec.is_minimized,
        factors,
      )
      trial.update(ident)
      trial['target_matches_metadata'] = compatible
      trial['gpu_count'] = meta.get('gpu.count')
      trial['configured_eval_period_sec'] = meta.get(
        'workload.eval_period_time_sec'
      )
      trial['preemptions'] = (
        pd.to_numeric(frame['preemption_count'], errors='coerce').max()
        if 'preemption_count' in frame
        else None
      )
      records.append(trial)
      scenarios.extend({**ident, **s} for s in trial_scenarios)
    except (
      ValueError,
      OSError,
      json.JSONDecodeError,
      pd.errors.ParserError,
    ) as exc:
      audit.append({'path': str(relative), 'reason': str(exc)})
  return (
    pd.DataFrame(records),
    pd.DataFrame(scenarios),
    pd.DataFrame(audit, columns=['path', 'reason']),
  )


def summarize(trials, scenarios, groups=('workload', 'framework')):
  groups = list(groups)
  summary = (
    trials.groupby(groups, dropna=False)
    .agg(
      trials=('source', 'size'),
      submissions=('submission', 'nunique'),
      median_eval_fraction=('evaluation_fraction', 'median'),
      p25_eval_fraction=('evaluation_fraction', lambda x: x.quantile(0.25)),
      p75_eval_fraction=('evaluation_fraction', lambda x: x.quantile(0.75)),
      median_evaluations=('n_evaluations', 'median'),
      targets_observed=('target_status', lambda x: (x == 'observed').sum()),
    )
    .reset_index()
  )
  if scenarios.empty:
    return summary, pd.DataFrame()
  sensitivity = (
    scenarios.groupby(groups + ['factor'])
    .agg(
      target_trials=('source', 'size'),
      detected=('detection_status', lambda x: (x == 'observed').sum()),
      censored=('detection_status', lambda x: (x == 'censored').sum()),
      median_delay_submission_sec=('detection_delay_submission_sec', 'median'),
      median_removed_eval_fraction=('removed_evaluation_fraction', 'median'),
    )
    .reset_index()
  )
  return summary, sensitivity


def plot_overhead(summary, path):
  """Plot per-trial medians and interquartile ranges, not confidence intervals."""
  import matplotlib

  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  data = summary.sort_values(['median_eval_fraction', 'workload', 'framework'])
  y = np.arange(len(data))
  median = data.median_eval_fraction.to_numpy() * 100
  lower = data.p25_eval_fraction.to_numpy() * 100
  upper = data.p75_eval_fraction.to_numpy() * 100
  labels = [
    f'{workload} ({framework}; n={count})'
    for workload, framework, count in zip(
      data.workload, data.framework, data.trials
    )
  ]
  fig, ax = plt.subplots(figsize=(10, max(4, len(data) * 0.3)))
  ax.errorbar(
    median, y, xerr=[median - lower, upper - median], fmt='o', capsize=3
  )
  ax.set_yticks(y, labels)
  ax.set_xlabel('Evaluation time / recorded wall-clock time (%)')
  ax.set_title(
    'Trial medians and interquartile ranges; not confidence intervals'
  )
  ax.set_xlim(left=0)
  ax.grid(axis='x', alpha=0.2)
  fig.tight_layout()
  fig.savefig(path, dpi=160)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--log-root', type=Path, default=Path('logs/self_tuning'))
  parser.add_argument(
    '--targets', type=Path, default=Path(DEFAULT_TARGETS_PATH)
  )
  parser.add_argument('--output-dir', type=Path, required=True)
  args = parser.parse_args()
  if not args.log_root.is_dir():
    parser.error(f'Log directory does not exist: {args.log_root}')
  if args.output_dir.exists():
    if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
      parser.error(f'Output directory must be empty: {args.output_dir}')
  config = WorkloadConfig.from_json(args.targets)
  trials, scenarios, audit = collect(args.log_root, config, factors=(2, 4))
  if trials.empty:
    parser.error('No valid trial measurements found.')
  summary, sensitivity = summarize(trials, scenarios)
  by_submission, by_submission_sensitivity = summarize(
    trials, scenarios, groups=('submission', 'workload', 'framework')
  )
  args.output_dir.mkdir(parents=True, exist_ok=True)
  for name, frame in (
    ('trials', trials),
    ('thinning_trials', scenarios),
    ('audit', audit),
    ('overhead_summary', summary),
    ('thinning_summary', sensitivity),
    ('overhead_by_submission', by_submission),
    ('thinning_by_submission', by_submission_sensitivity),
  ):
    frame.to_csv(args.output_dir / f'{name}.csv', index=False)
  plot_overhead(summary, args.output_dir / 'overhead_summary.png')
  input_files = sorted(
    path
    for path in args.log_root.rglob('*')
    if path.is_file()
    and path.name in ('eval_measurements.csv', 'meta_data_0.json')
  )
  input_hashes = {
    str(path.relative_to(args.log_root)): hashlib.sha256(
      path.read_bytes()
    ).hexdigest()
    for path in input_files
  }
  (args.output_dir / 'input_hashes.json').write_text(
    json.dumps(input_hashes, indent=2) + '\n'
  )
  metadata = {
    'log_root': str(args.log_root),
    'targets': str(args.targets),
    'targets_sha256': hashlib.sha256(args.targets.read_bytes()).hexdigest(),
    'benchmark_version_label': config.benchmark_version,
    'trial_files_included': len(trials),
    'trial_files_excluded': len(audit),
    'target_status_counts': trials.target_status.value_counts().to_dict(),
    'target_metadata_matches': int(trials.target_matches_metadata.sum()),
    'input_files_hashed': len(input_hashes),
    'factors': [2, 4],
  }
  (args.output_dir / 'metadata.json').write_text(
    json.dumps(metadata, indent=2) + '\n'
  )
  print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
  main()
