# SPDX-License-Identifier: CC0-1.0

# environment-cuda (NVIDIA CUDA GPU)

NVIDIA CUDA variant. Add it on top of the CPU base environment in [../environment/](../environment/): set up `semantic-filter` first, then add `semantic-filter-cuda`.

The variant is selected manually with `--env semantic-filter-cuda`. Nothing detects CUDA automatically.

| File | Purpose |
| --- | --- |
| [environment.yml](./environment.yml) | Conda environment `semantic-filter-cuda`: Python 3.12.16 and the same conda-forge packages as the CPU environment, with `pytorch=2.15.0` pinned to the CUDA build `cuda129_generic_py312_hb604262_206` |
| [tests/](./tests/) | Placeholder for CUDA-specific tests |

## Setup

```bash
bash environment/environment/setup-environment.sh
bash environment/environment/setup-environment.sh --env semantic-filter-cuda
```

Preview without changes:

```bash
bash environment/environment/setup-environment.sh --env semantic-filter-cuda --dry-run
```

## CI

GitHub Actions CI runs on CPU-only runners. It installs only the CPU base environment and runs a dry run of the setup script for `semantic-filter-cuda`. The CUDA environment itself is not created in CI.

## Remaining work

Dockerfiles are planned as described in [../README.md](../README.md#planned-work).
