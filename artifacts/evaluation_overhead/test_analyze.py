"""Tests for measured overhead and censored thinning scenarios."""

import json

import pandas as pd
import pytest

from artifacts.evaluation_overhead.analyze import (
  analyze_trial,
  collect,
  summarize,
)
from scoring.config import WorkloadConfig, WorkloadTarget


def sample():
  return pd.DataFrame(
    {
      'accumulated_eval_time': [2, 5, 9, 14, 20],
      'accumulated_submission_time': [1, 11, 21, 31, 41],
      'total_duration': [4, 17, 31, 46, 62],
      'validation/loss': [2, 0.5, 2, 2, 0.4],
    }
  )


def test_thinning_detects_later_crossing_and_counts_removed_times():
  trial, scenarios = analyze_trial(
    sample(), 1.0, 'validation/loss', True, [2, 4]
  )
  assert trial['evaluation_fraction'] == pytest.approx(20 / 62)
  assert trial['target_status'] == 'observed'
  for scenario in scenarios:
    assert scenario['first_target_index'] == 1
    assert scenario['retained_target_index'] == 4
    assert scenario['detection_delay_submission_sec'] == 30
  assert scenarios[0]['removed_evaluation_time_sec'] == 8
  assert scenarios[1]['removed_evaluation_time_sec'] == 12


def test_missing_later_crossing_is_censored_not_failure():
  frame = sample().iloc[:4]
  _, scenarios = analyze_trial(frame, 1.0, 'validation/loss', True, [2])
  assert scenarios[0]['detection_status'] == 'censored'
  assert scenarios[0]['detection_delay_submission_sec'] is None
  assert scenarios[0]['retained_target_index'] is None


def test_maximize_target_and_initial_eval_retained():
  frame = sample().rename(columns={'validation/loss': 'validation/accuracy'})
  trial, scenarios = analyze_trial(
    frame, 1.5, 'validation/accuracy', False, [2]
  )
  assert trial['target_status'] == 'observed'
  assert scenarios[0]['detection_delay_submission_sec'] == 0


@pytest.mark.parametrize(
  'target,metric,status',
  [
    (None, 'validation/loss', 'target_or_metric_unavailable'),
    (1.0, 'validation/missing', 'target_or_metric_unavailable'),
    (0.0, 'validation/loss', 'not_observed'),
  ],
)
def test_missing_or_unreached_target_not_treated_as_failure(
  target, metric, status
):
  trial, scenarios = analyze_trial(sample(), target, metric, True, [2])
  assert trial['target_status'] == status
  assert scenarios == []


def test_nonfinite_metric_and_nonmonotonic_time():
  frame = sample()
  frame.loc[1, 'validation/loss'] = float('nan')
  trial, scenarios = analyze_trial(frame, 1.0, 'validation/loss', True, [2])
  assert trial['target_status'] == 'nonfinite_metric'
  assert scenarios == []
  frame.loc[2, 'accumulated_eval_time'] = 1
  with pytest.raises(ValueError, match='non-monotonic'):
    analyze_trial(frame, 1.0, 'validation/loss', True, [2])


def test_collect_checks_metadata_and_audits_bad_timing(tmp_path):
  config = WorkloadConfig(
    benchmark_version='test',
    base_workloads=('example',),
    held_out_workloads=(),
    workloads={'example': WorkloadTarget('loss', 'minimize', 1.0, 10)},
  )
  trial_dir = tmp_path / 'optimizer' / 'study_0' / 'example_jax' / 'trial_1'
  trial_dir.mkdir(parents=True)
  sample().to_csv(trial_dir / 'eval_measurements.csv', index=False)
  metadata = {
    'workload.validation_target_value': 2.0,
    'workload.target_metric_name': 'loss',
  }
  (trial_dir / 'meta_data_0.json').write_text(json.dumps(metadata))
  trials, scenarios, audit = collect(tmp_path, config, [2])
  assert len(trials) == 1 and scenarios.empty and audit.empty
  assert not trials.iloc[0].target_matches_metadata
  assert trials.iloc[0].target_status == 'target_or_metric_unavailable'
  metadata['workload.validation_target_value'] = 1.0
  (trial_dir / 'meta_data_0.json').write_text(json.dumps(metadata))
  trials, scenarios, audit = collect(tmp_path, config, [2])
  assert len(scenarios) == 1
  summary, sensitivity = summarize(trials, scenarios)
  assert summary.iloc[0].trials == 1
  assert sensitivity.iloc[0].detected == 1
  frame = sample()
  frame.loc[1, 'total_duration'] = 0
  frame.to_csv(trial_dir / 'eval_measurements.csv', index=False)
  trials, scenarios, audit = collect(tmp_path, config, [2])
  assert trials.empty and scenarios.empty and len(audit) == 1
