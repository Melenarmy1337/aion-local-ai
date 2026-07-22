#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
AI_DIR="$SCRIPT_DIR/AI"

if [ -x "$AI_DIR/.runtime/python/current/bin/python" ]; then
  PYTHON_EXE="$AI_DIR/.runtime/python/current/bin/python"
else
  PYTHON_EXE="${PYTHON:-python3}"
fi

cd "$AI_DIR"
export PYTHONPATH="$AI_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_EXE" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 14) else 1)' || {
  echo "Python 3.14 oder neuer wird benoetigt. Setze PYTHON=/pfad/zu/python3.14."
  exit 1
}
exec "$PYTHON_EXE" -m aion.cli gui
