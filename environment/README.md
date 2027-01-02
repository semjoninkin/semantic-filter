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

| Hardware | Conda environments |
| --- | --- |
| CPU only | `semantic-filter` |
| NVIDIA CUDA GPU (Linux) | `semantic-filter` and `semantic-filter-cuda` |
| Apple Silicon / Metal GPU (macOS) | `semantic-filter` and `semantic-filter-metal` (placeholder) |

The CUDA variant is selected manually with `--env semantic-filter-cuda`. There is no automatic CUDA detection.

The names differ from the embeddings environments (`environment`, `environment-cuda`, `environment-metal`), so both projects can keep their environments on the same machine.

## Dependencies

Every dependency is a conda-forge package pinned directly in the environment file, as in the embeddings layout. The CPU environment pins Python 3.12.16, `pyyaml=6.0.5`, `pytest=9.2.0`, `nltk=3.10.4`, `spacy=3.8.21`, `spacy-model-en_core_web_sm=3.8.0`, `pytorch=2.15.0` with the CPU build string `cpu_generic_py312_he39f7a4_6`, and `transformers=5.27.1`.

conda-forge does not publish PyTorch 2.16.0. The closest available version is 2.15.0, so both the CPU and CUDA environments pin 2.15.0.

The CUDA environment pins the same packages, with `pytorch=2.15.0` and the CUDA build string `cuda129_generic_py312_hb604262_206`.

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

CI creates `semantic-filter` from its YAML file with `mamba-org/setup-micromamba`. The existing jobs keep their names. A separate job runs the test suite inside that environment, runs the sync script, and previews `semantic-filter-cuda` with a dry run.

## Remaining work

Dockerfiles for the CPU and CUDA variants are not included yet. The compiler toolchain script from the embeddings layout is not included, because the pinned conda-forge packages are prebuilt. The Metal dependencies are not defined yet.
