# SPDX-License-Identifier: CC0-1.0

# Environment

Conda environments for the semantic filter. The layout follows three variants: a CPU base, an NVIDIA CUDA variant, and an Apple Silicon placeholder.

```text
environment/
├── README.md
├── sync-conda-environments.sh
├── environment/                 # CPU base, always required, installed in CI
│   ├── environment.yml          # name: semantic-filter
│   ├── setup-environment.sh
│   └── tests/
├── environment-cuda/            # added on top of the base, dry run only in CI
│   ├── environment.yml          # name: semantic-filter-cuda
│   ├── README.md
│   └── tests/
└── environment-metal/           # placeholder
    ├── environment.yml          # name: semantic-filter-metal
    ├── README.md
    └── tests/
```

## Which environment fits

The CPU base `semantic-filter` is always required. GPU variants are added on top of it. They never replace it.

| Target hardware | Conda environments |
| --- | --- |
| CPU only | `semantic-filter` |
| NVIDIA CUDA GPU (Linux) | `semantic-filter` and `semantic-filter-cuda` |
| Apple Silicon / Metal GPU (macOS) | `semantic-filter` and `semantic-filter-metal` (placeholder) |

The CUDA variant is selected manually with `--env semantic-filter-cuda`. There is no automatic CUDA detection.

The names differ from the embeddings environments (`environment`, `environment-cuda`, `environment-metal`), so both projects can keep their environments on the same machine.

## Dependencies

The CPU environment installs Python 3.12.16 and pip from conda-forge, then installs the pinned packages from [filter/requirements.txt](../filter/requirements.txt) through a pip `-r` entry. That file stays the single list of package pins, shared with the existing pip-based CI jobs.

The CUDA environment installs the same file, then replaces the CPU wheel of torch with `torch==2.16.0+cu132` from the PyTorch CUDA 13.2 wheel index. The torch version matches the CPU pin `2.16.0+cpu`.

The Metal environment is a scaffold with no dependencies yet.

## Setup

```bash
bash environment/environment/setup-environment.sh
bash environment/environment/setup-environment.sh --env semantic-filter-cuda
```

Options: `--env <name>`, `--recreate`, `--skip-tests`, `--dry-run`.

Check local environment names without changing them:

```bash
bash environment/sync-conda-environments.sh
```

## CI

A separate CI job creates `semantic-filter` from its YAML file, runs the existing test suite inside it, runs the sync script, and previews `semantic-filter-cuda` with a dry run. The existing pip-based jobs stay unchanged.

## Remaining work

Dockerfiles for the CPU and CUDA variants are not included yet. The compiler toolchain script from the embeddings layout is not included, because the pinned packages are wheels. The Metal dependencies are not defined yet.
