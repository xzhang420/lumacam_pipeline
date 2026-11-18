#!/usr/bin/env sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if ! command -v python3 >/dev/null 2>&1; then
  echo "Install Python 3.10 or newer with venv support, then rerun setup. No system changes were made." >&2
  exit 1
fi
exec python3 "$script_dir/setup_environment.py" "$@"
