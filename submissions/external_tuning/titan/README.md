# TITAN

TITAN is a hybrid spectral-adaptive training algorithm for the AlgoPerf
PyTorch submission interface (external tuning ruleset).

## Update rule

- **Hidden matrices** (2-D parameters by default, optionally all tensors with
  `ndim > 2` under `conv_mode=True`): exponential momentum followed by quintic
  Newton-Schulz orthogonalization, with the update rescaled by
  `sqrt(max(1, rows / cols))`.
- **Adaptive branch** (embeddings, workload-declared output heads, 1-D
  parameters, and every parameter not orthogonalized): a bias-corrected Adam
  step with decoupled weight decay.

The two branches use independent learning rates (`matrix_lr` for the
orthogonalized branch, `learning_rate` for the adaptive branch).

## Schedule

A linear warmup followed by a cosine decay over the workload's `step_hint`,
built inside the submission with a `LambdaLR`. There is no second SGD phase.

## External tuning search space

`tuning_search_space.json` is workload-agnostic:

| Hyperparameter | Range / points |
| --- | --- |
| `learning_rate` | `[1e-4, 3e-3]` (log) |
| `matrix_lr` | `[1e-3, 2e-2]` (log) |
| `one_minus_beta1` | `[0.01, 0.25]` (log) |
| `beta2` | `0.98`, `0.99`, `0.999` |
| `weight_decay` | `[1e-4, 0.2]` (log) |
| `warmup_factor` | `0.05`, `0.1` |
| `ns_steps` | `3`, `5` |
| `conv_mode` | `false`, `true` |
| `label_smoothing` | `0.0`, `0.1` |
| `dropout_rate` | `0.0`, `0.1` |

## Verified environment

The development-workload verification in
[`dev_verification.log`](https://github.com/furqan-y-khan/TITAN/blob/main/algoperf_submission/dev_verification.log)
was produced on Kaggle's 2x Tesla T4 image (2026-12-11) with the following
environment (conda-style pins):

```yaml
name: algoperf
channels:
  - defaults
dependencies:
  - python=3.13
  - pip:
      - algoperf==0.5.1.dev
      - tensorflow==2.21.0
      - tensorflow-datasets==4.9.10
      - torch==2.11.0
      - torchvision==0.26.0
      - jax==0.11.1
      - numpy==2.1.3
      - clu==0.0.12
      - gputil==1.4.0
      - psutil==5.9.5
      - pandas==2.3.3
      - absl-py
      - tensorboard==2.21.0
```

## Files

- `submission.py`: AlgoPerf PyTorch submission interface.
- `titan_optimizer.py`: self-contained optimizer implementation.
- `tuning_search_space.json`: external tuning search space.
- `submission_info.yml`: authoring metadata (name, authors, affiliation,
  description).
- `README.md`: this file, including the verified environment.

Licensed under the Apache License 2.0. The implementation and development
workload verification are maintained at
<https://github.com/furqan-y-khan/TITAN>.
