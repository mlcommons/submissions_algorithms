"""File to compute speedups (i.e. geometric means between runtimes)."""

import pickle

import numpy as np
import pandas as pd
from absl import app, flags
from scipy import stats

from scoring.config import DEFAULT_TARGETS_PATH, WorkloadConfig
from scoring.performance_profile import get_workloads_time_to_target

flags.DEFINE_string('results_txt', None, 'Path to full scoring results file.')
flags.DEFINE_string(
  'workload_targets',
  DEFAULT_TARGETS_PATH,
  'Path to the version-specific workload_targets*.json scoring config.',
)
flags.DEFINE_string(
  'base',
  'prize_qualification_baseline',
  'Base submission to compare to. Defaults to the `prize_qualification_baseline`.',
)
flags.DEFINE_string('comparison', None, 'Submission to compute the speedup of.')
flags.DEFINE_boolean(
  'self_tuning_ruleset',
  False,
  'Whether the self-tuning ruleset is being scored.',
)
flags.DEFINE_boolean(
  'save_results', False, 'Whether to save the results to disk.'
)
FLAGS = flags.FLAGS

# Legacy runtime budgets and self-tuning factor. Both only apply to targets files
# without `max_allowed_runtime_sec`.
MAX_BUDGETS = {
  'criteo1tb': 7703,
  'fastmri': 8859,
  'imagenet_resnet': 63_008,
  'imagenet_vit': 77_520,
  'librispeech_conformer': 61_068,
  'librispeech_deepspeech': 55_506,
  'ogbg': 18_477,
  'wmt': 48_151,
}
LEGACY_SELF_TUNING_RUNTIME_FACTOR = 3


def max_runtime_sec(config, workload_name, self_tuning_ruleset):
  """Get the maximum runtime budget of a base workload in seconds.

  Args:
      config (WorkloadConfig): The version-specific scoring config.
      workload_name (str): Name of the base workload.
      self_tuning_ruleset (bool): Whether the self-tuning ruleset is scored.

  Returns:
      float: The maximum runtime budget.
  """
  if config.workloads[workload_name].max_allowed_runtime_sec is not None:
    return config.max_runtime_sec(workload_name, self_tuning_ruleset)
  factor = LEGACY_SELF_TUNING_RUNTIME_FACTOR if self_tuning_ruleset else 1
  return factor * MAX_BUDGETS[workload_name]


def replace_inf(row, config, self_tuning_ruleset):
  """Replace ifs with maximum runtime budget (+1 second).

  Args:
      row (pd.Series): The original row.
      config (WorkloadConfig): The version-specific scoring config.
      self_tuning_ruleset (bool): Whether the self-tuning ruleset is scored.

  Returns:
      pd.Series: The row with infs replaced.
  """
  max_runtime_workload = max_runtime_sec(config, row.name, self_tuning_ruleset)
  row.replace(np.inf, max_runtime_workload + 1, inplace=True)
  return row


def compute_speedup():
  """Compute speedup between two algorithms."""
  config = WorkloadConfig.from_json(FLAGS.workload_targets)

  # Load results from disk
  with open(FLAGS.results_txt, 'rb') as f:
    results = pickle.load(f)

  # Compute median over runtimes for both training algorithms
  base_results = get_workloads_time_to_target(
    results[FLAGS.base],
    FLAGS.base,
    config,
    time_col='score',
    self_tuning_ruleset=FLAGS.self_tuning_ruleset,
  )
  comparison_results = get_workloads_time_to_target(
    results[FLAGS.comparison],
    FLAGS.comparison,
    config,
    time_col='score',
    self_tuning_ruleset=FLAGS.self_tuning_ruleset,
  )

  # Merge results
  merged_results = pd.concat([base_results, comparison_results]).transpose()

  # Ignore workload variants (only consider base workloads) for speedup
  merged_results = merged_results.loc[
    merged_results.index.isin(config.base_workloads)
  ]

  # Replace infs with maximum runtime budget (+1 second)
  merged_results = merged_results.apply(
    replace_inf, axis=1, args=(config, FLAGS.self_tuning_ruleset)
  )

  # Compute speedup
  merged_results['speedup'] = (
    merged_results[f'{FLAGS.comparison}'] / merged_results[f'{FLAGS.base}']
  )
  speedups = merged_results['speedup'].to_numpy()
  mean_speedup = stats.gmean(speedups)  # Geometric mean over workload speedups

  print(merged_results, end='\n\n')
  print(
    f'Average speedup of {FLAGS.comparison} compared to {FLAGS.base}: {mean_speedup} or roughly {(1 - mean_speedup):.1%}'
  )

  if FLAGS.save_results:
    # Optionally save results to disk
    print('Saving results to disk...')
    filename = (
      f'{FLAGS.comparison}_vs_{FLAGS.base}_speedup_{(1 - mean_speedup):.1%}.csv'
    )
    merged_results.to_csv(filename)


def main(_):
  """Main function to compute speedup between two algorithms."""
  compute_speedup()


if __name__ == '__main__':
  flags.mark_flag_as_required('results_txt')
  flags.mark_flag_as_required('comparison')
  app.run(main)
