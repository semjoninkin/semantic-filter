# SPDX-License-Identifier: CC0-1.0

# environment-cuda (NVIDIA CUDA GPU)

NVIDIA CUDA variant. Add it on top of the CPU base environment in [../environment/](../environment/): set up `semantic-filter` first, then add `semantic-filter-cuda`.

The variant is selected manually with `--env semantic-filter-cuda`. Nothing detects CUDA automatically.

| File | Purpose |
| --- | --- |
| [environment.yml](./environment.yml) | Conda environment `semantic-filter-cuda`: Python 3.12.16 and the pins of `filter/requirements.txt`, with the CUDA build `torch==2.16.0+cu132` in place of the CPU wheel |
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

A CUDA Dockerfile is not included yet.
