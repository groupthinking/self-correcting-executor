# Agent guide (Cursor, Grok Build, Codex, Copilot)

Orientation for any coding agent. Keep it short; deeper maps live in
[`docs/REPO_MAP.md`](docs/REPO_MAP.md) and the cost/automation inventory in
[`docs/AUTOMATION_AUDIT.md`](docs/AUTOMATION_AUDIT.md).

## Commands (no Docker, no API keys needed)

| Goal | Command | Time |
| --- | --- | --- |
| Install verification deps | `bash scripts/install-dev-deps.sh` | ~15 s cold |
| Fast gate before every push | `scripts/check.sh` (or `make check`) | ~15 s |
| Exactly what CI runs | `scripts/check.sh ci` | ~25 s |
| MCP handler baseline | `scripts/check.sh mcp` | ~2 s |
| Frontend | `bash scripts/install-dev-deps.sh --frontend && scripts/check.sh frontend` | ~1 min |

Baseline on `master`: 136 tests pass, 3 skip (they need a live QPU, HTTP
service or specific environment). `black --check .` must pass; `flake8` is
advisory.

## Cursor Cloud specific instructions

- Do not `pip install -r requirements.txt` for tests. It pulls torch,
  transformers and the D-Wave SDK (multi-GB) and nothing in `tests/` imports
  them. `requirements-ci.txt` is the test stack; `--full` is only for running
  the app itself.
- Tests need no secrets. `OPENAI_API_KEY`, `DWAVE_API_TOKEN` and
  `SERVICE_HEALTH_URL` are only for live integrations; the suite uses
  controlled fixtures instead.
- Run `scripts/check.sh` once before committing and push once. Each push
  starts Python CI, CodeQL, CodeRabbit and the Cursor PR approval automation.
- Do not poll or wait on Cursor Bugbot: it is not running on this repo.
  Use `gh pr checks <n>` and stop when the required checks are terminal.
- Dependabot PRs: do not create fix branches for them unless asked.
- Root-level `test_*.py` files are not collected (`pytest.ini` sets
  `testpaths = tests`); add new tests under `tests/`.
- Never commit `.env*` (only `.env.example`), generated dumps
  (`repomix-output.xml`) or `*.bak*` files; they are gitignored.
- `.cursorindexingignore` keeps lockfiles, session summaries and archived
  ports out of the semantic index. They stay readable; grep them when needed.
