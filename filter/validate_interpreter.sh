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

# conda-forge Python ships only a small part of the test package.
# Load the matching CPython regression suite from the upstream source archive.
py_version="$(python -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
suite_dir="$(mktemp -d)"
archive="$suite_dir/Python-$py_version.tar.xz"
curl -fsSL "https://www.python.org/ftp/python/$py_version/Python-$py_version.tar.xz" -o "$archive"
tar -xJf "$archive" -C "$suite_dir" "Python-$py_version/Lib/test"
export PYTHONPATH="$suite_dir/Python-$py_version/Lib${PYTHONPATH:+:$PYTHONPATH}"
exec python -m test -j0 --timeout 600 "${modules[@]}"
