#!/usr/bin/env bash
# SPDX-License-Identifier: CC0-1.0
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
list_file="$script_dir/interpreter_tests.txt"

python --version
python -c 'import sys; print(sys.executable)'

if ! python -c "import test.support"; then
  echo "Error: this interpreter lacks its test suite (cannot import test.support)." >&2
  exit 1
fi

modules=()
while IFS= read -r line || [[ -n "$line" ]]; do
  if [[ "$line" =~ ^[[:space:]]*([^[:space:]#]+)[[:space:]]*(#.*)?$ ]]; then
    modules+=("${BASH_REMATCH[1]}")
  elif [[ ! "$line" =~ ^[[:space:]]*(#.*)?$ ]]; then
    echo "Error: invalid entry in $list_file: $line" >&2
    exit 1
  fi
done < "$list_file"

if (( ${#modules[@]} == 0 )); then
  echo "Error: no test modules found in $list_file." >&2
  exit 1
fi

if python -c "import test.__main__" >/dev/null 2>&1; then
  exec python -m test -j0 --timeout 600 "${modules[@]}"
fi

# conda-forge Python ships the test package without test.__main__.
exec python -m test.regrtest -j0 --timeout 600 "${modules[@]}"
