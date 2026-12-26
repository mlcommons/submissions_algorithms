# Initial findings: evaluation overhead

Exploratory snapshot from `logs/self_tuning` at repository commit `e191c2bb`,
using `scoring/workload_targets.json` (SHA-256
`f50221bcddc1157a2c666024620b446712b734bee9f0d4e24dae0208b72d5409`).
Reproduce using [README.md](README.md). The targets file labels itself v0.6;
matching a logged target value and metric does not prove all runs used the
same benchmark version, implementation, dataset, or hardware configuration.

## Coverage

- 477 logged trial files across 18 submission directories and nine workloads;
  all were usable for timing and matched the configured target value and
  metric name in their own metadata. These are trial files, not independent
  experiments or a representative sample of all benchmark submissions.
- All 477 metadata records report four GPUs and all measurement files report
  zero preemptions. GPU model and full provenance were not independently
  verified. There are 206 trials with a logged validation-target crossing;
  271 have no such observed crossing. An unobserved crossing does not prove
  that a method cannot reach the target.

## Measured wall-clock overhead

Median of per-trial `accumulated_eval_time / total_duration` at the last logged
evaluation. Trial counts and quartiles are in the generated CSVs.

| Workload | JAX | PyTorch |
| --- | ---: | ---: |
| Criteo1TB | 56.2% | 59.9% |
| FastMRI | 24.9% | 27.0% |
| FineWebEdu LM | 12.6% | 7.6% |
| ImageNet ResNet | 1.6% | 5.9% |
| ImageNet ViT | 2.7% | 5.6% |
| LibriSpeech Conformer | 6.3% | 2.7% |
| LibriSpeech DeepSpeech | 7.8% | 3.4% |
| OGBG | 21.6% | 7.2% |
| WMT | 49.7% | 26.1% |

The observed pool suggests Criteo1TB and JAX WMT deserve follow-up. These are
not controlled framework comparisons: submissions, training progress,
runtime, and other conditions can differ. Medians are trial-weighted and
include related optimizer variants. They do not establish a universal cost or
justify changing a benchmark interval.

## Retrospective thinning sensitivity

Among the 206 trials with an observed target crossing, retaining the first
evaluation and then every second recorded evaluation leaves 106 with an
observable retained crossing and 100 censored. Keeping every fourth leaves
60 observed and 146 censored. The median fraction of the **original logged
evaluation time** attached to discarded observations is 45.2% and 68.4%,
respectively. This is neither observed wall-clock savings nor a success rate
for a changed schedule.

Most retained crossings in this particular sample coincide with the first
original crossing; the median delay among observed cases is therefore zero.
That median excludes the many censored cases and must not be presented as an
unbiased delay estimate. In particular, runs that stopped at target often
contain no later evaluation from which to estimate a delayed crossing.

## Recommended follow-up

1. Verify software revisions, hardware models, pool composition, and timing
   semantics against the original runs; inspect early-evaluation startup costs.
2. Obtain longer traces that continue after the first target crossing, or run
   controlled paired experiments across candidate intervals and seeds. Measure
   wall-clock cost, target-detection delay, missed transient crossings, and
   any effect on stopping and scores.
3. Review candidate interval changes with the working group. No interval
   change is proposed from this retrospective analysis alone.
