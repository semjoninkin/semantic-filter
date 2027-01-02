# SPDX-License-Identifier: CC0-1.0

# Environment

Canonical description of the development environment for the semantic filter. The layout follows three variants: a CPU base, an NVIDIA CUDA variant, and an Apple Silicon placeholder.

```text
environment/
├── README.md
├── sync-conda-environments.sh                 # shared; checks */environment.yml
├── environment/
│   ├── environment.yml                        # name: semantic-filter (CPU, installed in CI)
│   ├── setup-environment.sh
│   └── tests/
├── environment-cuda/
│   ├── environment.yml                        # name: semantic-filter-cuda (NVIDIA CUDA, not installed in CI)
│   ├── README.md
│   └── tests/
└── environment-metal/
    ├── environment.yml                        # name: semantic-filter-metal (Apple Silicon placeholder)
    ├── README.md
    └── tests/
```

## Which environment fits

The CPU base environment [environment/](./environment/) is always required. The GPU variants are added **on top of** it; they never replace it.

| Hardware | Required folders | Conda environments |
| --- | --- | --- |
| CPU only | [environment/](./environment/) | `semantic-filter` |
| NVIDIA CUDA GPU (Linux) | [environment/](./environment/) **plus** [environment-cuda/](./environment-cuda/) | `semantic-filter`, `semantic-filter-cuda` |
| Apple Silicon / Metal GPU (macOS) | [environment/](./environment/) **plus** [environment-metal/](./environment-metal/) | `semantic-filter`, `semantic-filter-metal` (placeholder) |

The CUDA variant is selected manually with `--env semantic-filter-cuda`. There is no automatic CUDA detection.

The names `semantic-filter`, `semantic-filter-cuda`, and `semantic-filter-metal` differ from the embeddings environments (`environment`, `environment-cuda`, `environment-metal`), so both projects can keep their environments on the same machine.

## Dependencies

Every dependency is pinned with an exact version directly in its `environment.yml`, and `pytorch` is also pinned with a build string. The channels are `conda-forge` and `nodefaults`. There is no pip section and there are no requirements files.

| Package | `semantic-filter` (CPU) | `semantic-filter-cuda` |
| --- | --- | --- |
| `python` | `3.12.16` | `3.12.16` |
| `pyyaml` | `6.0.5` | `6.0.5` |
| `pytest` | `9.2.0` | `9.2.0` |
| `nltk` | `3.10.4` | `3.10.4` |
| `spacy` | `3.8.21` | `3.8.21` |
| `spacy-model-en_core_web_sm` | `3.8.0` | `3.8.0` |
| `pytorch` | `2.15.0=cpu_generic_py312_he39f7a4_6` | `2.15.0=cuda129_generic_py312_hb604262_206` (CUDA 12.9) |
| `transformers` | `5.27.1` | `5.27.1` |

The CUDA build of `pytorch` comes from conda-forge, not from the `pytorch` and `nvidia` channels that embeddings specifies, because the `pytorch` channel stops at 2.5.1 while conda-forge has 2.15.0. Both variants therefore install the same PyTorch version.

[environment-metal/environment.yml](./environment-metal/environment.yml) is a placeholder for native Conda on Apple Silicon Macs. Its dependency list is empty (`dependencies: []`), as in embeddings.

## Setup

Preview the steps without changing anything:

```bash
bash environment/environment/setup-environment.sh --dry-run
bash environment/environment/setup-environment.sh --env semantic-filter-cuda --dry-run
```

Create or update the environments:

```bash
bash environment/environment/setup-environment.sh --env semantic-filter
bash environment/environment/setup-environment.sh --env semantic-filter-cuda   # NVIDIA CUDA GPU only
```

Options: `--env <name>` (default `semantic-filter`), `--recreate`, `--skip-tests`, `--dry-run`.

The shared script [sync-conda-environments.sh](./sync-conda-environments.sh) checks local Conda environments against every `environment/*/environment.yml` and makes no changes. A missing CPU base environment fails the check; absent CUDA and Metal environments are reported as skipped.

```bash
bash environment/sync-conda-environments.sh
```

## CI

The workflows [.github/workflows/validation-lexicon-filter.yml](../.github/workflows/validation-lexicon-filter.yml) and [.github/workflows/validate.yml](../.github/workflows/validate.yml) install the CPU environment from [environment/environment.yml](./environment/environment.yml) with `mamba-org/setup-micromamba@f457c30a868e4760d3a6fcea5f25dc655b8edf39` (v3.2.1) and micromamba `2.10.0-1`. Environment caching is enabled, with a separate cache key for each job.

| Job | Environment checks |
| --- | --- |
| Semantic Filter Tests and Dry Run | Runs the filter, the test suite, and the baseline comparisons in `semantic-filter` |
| Stage 2 Dictionary Scoring | Scores dictionaries in `semantic-filter` |
| validate | Checks `words.yaml` in `semantic-filter` |
| Conda CPU Environment | Runs the test suite in `semantic-filter`, runs `sync-conda-environments.sh`, and runs the setup dry run for `semantic-filter-cuda` |

CI never installs `semantic-filter-cuda` or `semantic-filter-metal`. The CUDA variant appears in CI only as a dry run of the setup script.

The conda-forge Python package omits most of the CPython regression suite. The interpreter check `filter/validate_interpreter.sh` downloads the matching CPython source archive from python.org to run those regression tests.

## Planned work

Dockerfiles and the scripts that install system and GPU programs are planned for a separate branch after this one is merged.
