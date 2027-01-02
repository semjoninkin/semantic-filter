# SPDX-License-Identifier: CC0-1.0

# environment-metal (Apple Silicon / Metal)

Placeholder for Apple Silicon Macs with the Metal / MPS backends. Add it on top of the CPU base environment in [../environment/](../environment/).

Linux containers do not expose the Apple Metal GPU, so this variant targets a native macOS Conda setup and has no Dockerfile.

| File | Purpose |
| --- | --- |
| [environment.yml](./environment.yml) | Scaffold for the Conda environment `semantic-filter-metal` (`conda-forge`, `nodefaults`, no dependencies yet) |
| [tests/](./tests/) | Placeholder for Metal-specific tests |

## CI

This variant is not installed by GitHub Actions CI.
