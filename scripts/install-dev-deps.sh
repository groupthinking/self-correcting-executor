#!/usr/bin/env bash
# Idempotent install of the lightweight verification stack (requirements-ci.txt)
# plus the pinned TypeScript validator. Used by local shells, Cursor cloud
# agents (.cursor/environment.json) and anything else that needs `check.sh`.
#
# The full requirements.txt (torch, transformers, the D-Wave Ocean SDK, ...) is
# NOT installed here: the test suite does not import it. Pass --full to install it.
# Pass --frontend to also run `npm ci` for the React app.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WITH_FULL=0
WITH_FRONTEND=0
for arg in "$@"; do
  case "$arg" in
    --full) WITH_FULL=1 ;;
    --frontend) WITH_FRONTEND=1 ;;
    *) echo "unknown option: $arg (expected --full and/or --frontend)" >&2; exit 2 ;;
  esac
done

PIP_FLAGS=(--quiet --disable-pip-version-check)
in_venv="$(python3 -c 'import sys; print(int(sys.prefix != sys.base_prefix))')"
if [[ "$in_venv" == "0" ]]; then
  stdlib="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])')"
  if [[ -f "$stdlib/EXTERNALLY-MANAGED" ]]; then
    PIP_FLAGS+=(--user --break-system-packages)
  else
    PIP_FLAGS+=(--user)
  fi
fi

python3 -m pip install "${PIP_FLAGS[@]}" -r requirements-ci.txt
if [[ "$WITH_FULL" == "1" ]]; then
  python3 -m pip install "${PIP_FLAGS[@]}" -r requirements.txt
fi

npm ci --ignore-scripts --no-audit --no-fund --prefix tools/typescript-validation
if [[ "$WITH_FRONTEND" == "1" ]]; then
  npm ci --no-audit --no-fund --prefix frontend
fi

echo "dev dependencies ready (full=$WITH_FULL frontend=$WITH_FRONTEND)"
