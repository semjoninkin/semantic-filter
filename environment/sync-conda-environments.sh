#!/usr/bin/env bash
# SPDX-License-Identifier: CC0-1.0
# Check local Conda environments against the name fields declared in
# environment/*/environment.yml.
#
# This script is read-only: it never deletes or recreates environments.
# The optional environments semantic-filter-cuda and semantic-filter-metal
# may be absent. A missing optional environment is reported as skipped.

set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: environment/sync-conda-environments.sh [-h|--help]

Check local Conda environments against environment/*/environment.yml.
This script makes no changes.

Options:
  -h, --help  Show this help message and exit.

Environment variables:
  CONDA_BIN   Optional path to conda, mamba, or micromamba.
  MAMBA_BIN   Optional path to mamba or micromamba.
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Error: unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_DIR="${SCRIPT_DIR}"

find_manager() {
  local candidate
  for candidate in "${CONDA_BIN:-}" "${MAMBA_BIN:-}"; do
    if [ -n "${candidate}" ] && [ -x "${candidate}" ]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  for candidate in conda mamba micromamba; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      command -v "${candidate}"
      return 0
    fi
  done
  for candidate in \
    "${HOME}/miniforge3/bin/conda" \
    "${HOME}/miniforge3/bin/mamba" \
    "${HOME}/micromamba/bin/micromamba" \
    "${HOME}/miniconda3/bin/conda"
  do
    if [ -x "${candidate}" ]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

CONDA_CMD="$(find_manager || true)"
if [ -z "${CONDA_CMD}" ]; then
  printf 'Error: conda, mamba, or micromamba executable not found.\n' >&2
  exit 1
fi

read_yaml_name() {
  awk '
    /^[[:space:]]*name[[:space:]]*:/ {
      val = $0
      sub(/^[[:space:]]*name[[:space:]]*:[[:space:]]*/, "", val)
      sub(/[[:space:]]*#.*$/, "", val)
      sub(/[[:space:]]+$/, "", val)
      print val
      exit
    }
  ' "$1"
}

YAML_FILES=()
while IFS= read -r f; do
  [ -n "${f}" ] && YAML_FILES+=("${f}")
done < <(find "${ENV_DIR}" -mindepth 2 -maxdepth 2 -type f -name 'environment.yml' | LC_ALL=C sort)

list_local_envs() {
  "${CONDA_CMD}" env list | awk '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    {
      name = $1
      if (name != "" && substr(name, 1, 1) != "/" && name != "*" && name != "+") {
        print name
      }
    }
  '
}

LOCAL_ENVS=()
while IFS= read -r ename; do
  [ -n "${ename}" ] && LOCAL_ENVS+=("${ename}")
done < <(list_local_envs)

in_list() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    if [ "${item}" = "${needle}" ]; then
      return 0
    fi
  done
  return 1
}

is_optional_env() {
  case "$1" in
    semantic-filter-cuda|semantic-filter-metal) return 0 ;;
    *) return 1 ;;
  esac
}

printf 'Conda environment check\n'
printf 'Conda binary: %s\n' "${CONDA_CMD}"
printf 'YAML directory: %s\n\n' "${ENV_DIR#"${REPO_ROOT}/"}"

COUNT_OK=0
COUNT_MISSING=0
COUNT_OPTIONAL_MISSING=0
FAILED=0

for yml in "${YAML_FILES[@]}"; do
  rel_path="${yml#"${REPO_ROOT}/"}"
  target_name="$(read_yaml_name "${yml}")"
  if [ -z "${target_name}" ]; then
    printf '[FAIL]    %s -> missing name field\n' "${rel_path}"
    FAILED=1
    continue
  fi
  if [ "${#LOCAL_ENVS[@]}" -gt 0 ] && in_list "${target_name}" "${LOCAL_ENVS[@]}"; then
    printf '[OK]      %s -> %s (local environment exists)\n' "${rel_path}" "${target_name}"
    COUNT_OK=$((COUNT_OK + 1))
    if ! smoke_out="$("${CONDA_CMD}" run -n "${target_name}" python -c 'import sys; py = sys.version.split()[0]; assert py == "3.12.16", py; print("Python " + py)' 2>&1)"; then
      printf '[FAIL]    %s -> %s\n' "${target_name}" "${smoke_out}"
      FAILED=1
    else
      printf '          %s\n' "$(printf '%s\n' "${smoke_out}" | tail -n 1)"
    fi
    continue
  fi
  if is_optional_env "${target_name}"; then
    printf '[SKIP]    %s -> optional %s not found locally\n' "${rel_path}" "${target_name}"
    COUNT_OPTIONAL_MISSING=$((COUNT_OPTIONAL_MISSING + 1))
  else
    printf '[MISSING] %s -> %s not found locally\n' "${rel_path}" "${target_name}"
    COUNT_MISSING=$((COUNT_MISSING + 1))
    FAILED=1
  fi
done

printf '\nSummary:\n'
printf '  Matched (OK):    %d\n' "${COUNT_OK}"
printf '  Missing:         %d\n' "${COUNT_MISSING}"
printf '  Optional absent: %d\n' "${COUNT_OPTIONAL_MISSING}"

if [ "${FAILED}" -ne 0 ]; then
  printf '\nEnvironment check failed.\n' >&2
  exit 1
fi

printf '\nEnvironment check passed.\n'
