#!/usr/bin/env bash
# Single verification entrypoint for local shells, Cursor/Grok Build cloud agents
# and CI. Every mode runs the same commands the Python CI workflow runs, so a
# green local run predicts a green PR without Docker.
#
#   scripts/check.sh            fast: black --check + pytest (no coverage), stop at first failure
#   scripts/check.sh ci         exactly what .github/workflows/python-ci.yml runs
#   scripts/check.sh frontend   lint + test + build for ./frontend (needs --frontend install)
#   scripts/check.sh mcp        in-process MCP handler baseline (docs/REPO_MAP.md)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mode="${1:-fast}"

case "$mode" in
  fast)
    python3 -m black --check .
    python3 -m pytest -q -x --no-header -p no:cacheprovider
    ;;
  ci)
    python3 -m black --check .
    python3 -m flake8 . || echo "flake8 found issues (advisory, matches CI)"
    python3 -m pytest --cov=.
    ;;
  frontend)
    (cd frontend && npm run lint && npm test && npm run build)
    ;;
  mcp)
    python3 -m scripts.verify_mcp_baseline
    ;;
  *)
    echo "usage: scripts/check.sh [fast|ci|frontend|mcp]" >&2
    exit 2
    ;;
esac
