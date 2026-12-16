"""End-to-end tests for the speedup computation"""

import glob
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from absl.testing import absltest

from scoring.config import DEFAULT_TARGETS_PATH, WorkloadConfig
from scoring.performance_profile import NUM_STUDIES

# `scoring.compute_speedups` must not be imported here: it defines the same absl
# flags as `scoring.score_submissions`, which another test module imports.

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_V05_TARGETS = os.path.join(_REPO_ROOT, 'scoring', 'workload_targets_v05.json')

# Runtime budgets (seconds) of the v0.5 external tuning ruleset.
_V05_BUDGETS = {
  'criteo1tb': 7703,
  'fastmri': 8859,
  'imagenet_resnet': 63_008,
  'imagenet_vit': 77_520,
  'librispeech_conformer': 61_068,
  'librispeech_deepspeech': 55_506,
  'ogbg': 18_477,
  'wmt': 48_151,
}


def _make_submission(config, reaches_targets):
  """Returns trials that reach every target at 100 seconds, or never do."""
  trials = []
  for workload in config.base_workloads:
    metric, target = config.metric_and_target(workload)
    miss = target + (1 if config.target_is_minimized(workload) else -1)
    for study in range(NUM_STUDIES):
      trials.append(
        {
          'workload': f'{workload}_jax',
          'study': f'study_{study}',
          'score': np.array([50.0, 100.0]),
          metric: np.array([miss, target if reaches_targets else miss]),
        }
      )
  return pd.DataFrame(trials)


class ComputeSpeedupsEndToEndTest(absltest.TestCase):
  def _compute_speedups(self, targets, self_tuning_ruleset):
    """Runs the script on synthetic results and returns the saved table."""
    config = WorkloadConfig.from_json(targets)
    results = {
      'base': _make_submission(config, reaches_targets=True),
      'cmp': _make_submission(config, reaches_targets=False),
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
      results_path = os.path.join(tmp_dir, 'results.pkl')
      with open(results_path, 'wb') as f:
        pickle.dump(results, f)
      process = subprocess.run(
        [
          sys.executable,
          '-m',
          'scoring.compute_speedups',
          '--workload_targets',
          targets,
          '--results_txt',
          results_path,
          '--base',
          'base',
          '--comparison',
          'cmp',
          f'--self_tuning_ruleset={self_tuning_ruleset}',
          '--save_results',
        ],
        # The results table is saved to the working directory.
        cwd=tmp_dir,
        env={**os.environ, 'PYTHONPATH': _REPO_ROOT},
        capture_output=True,
        text=True,
      )
      self.assertEqual(process.returncode, 0, msg=process.stderr)
      (csv_path,) = glob.glob(os.path.join(tmp_dir, '*.csv'))
      return pd.read_csv(csv_path, index_col=0)

  def _check_speedups(self, targets, self_tuning_ruleset, budgets):
    """Checks that missed targets count as the runtime budget + 1 second."""
    table = self._compute_speedups(targets, self_tuning_ruleset)
    self.assertCountEqual(table.index.tolist(), budgets.keys())
    for workload, budget in budgets.items():
      with self.subTest(workload=workload):
        row = table.loc[workload]
        self.assertEqual(row['base'], 100.0)
        self.assertEqual(row['cmp'], budget + 1)
        self.assertAlmostEqual(row['speedup'], (budget + 1) / 100.0)

  def _v06_budgets(self, factor):
    config = WorkloadConfig.from_json(DEFAULT_TARGETS_PATH)
    self.assertIn('finewebedu_lm', config.base_workloads)
    return {
      workload: factor * config.workloads[workload].max_allowed_runtime_sec
      for workload in config.base_workloads
    }

  def test_v06_external_tuning(self):
    self._check_speedups(DEFAULT_TARGETS_PATH, False, self._v06_budgets(1))

  def test_v06_self_tuning(self):
    self._check_speedups(DEFAULT_TARGETS_PATH, True, self._v06_budgets(1.5))

  def test_v05_external_tuning(self):
    self._check_speedups(_V05_TARGETS, False, _V05_BUDGETS)

  def test_v05_self_tuning(self):
    budgets = {workload: 3 * sec for workload, sec in _V05_BUDGETS.items()}
    self._check_speedups(_V05_TARGETS, True, budgets)


if __name__ == '__main__':
  absltest.main()
