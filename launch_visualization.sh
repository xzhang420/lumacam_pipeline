#!/usr/bin/env sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ ! -x "$script_dir/.venv/bin/python" ]; then
  echo "Run python3 setup_environment.py --install in the software folder first." >&2
  exit 1
fi
exec "$script_dir/.venv/bin/python" -m lumacam_pipeline.launcher visualization --root "$script_dir" "$@"
