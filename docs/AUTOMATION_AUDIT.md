# Automation audit: cloud agents, CI and local tooling

Snapshot taken 2026-12-16 against `master` at `66a5922`. Numbers come from
`gh run list`, `gh pr list`, the Cursor cloud-agent listing and the transcripts of
two automation runs. Estimates are labelled as such.

## Goal

Make this repo cheap and fast to work on from Grok Build / Cursor (cloud and
local) without weakening verification: one verification command everywhere,
fewer redundant automated runs, less context for agents to ingest.

## Inventory

| System | Where it is configured | What it does | Observed cost / issue |
| --- | --- | --- | --- |
| Python CI | `.github/workflows/python-ci.yml` | black, flake8 (advisory), pytest on 3.10 and 3.11 | ~55-65 s per job, two jobs. Fires on `push` and `pull_request` for the same SHA (22 push vs 19 PR runs in the last 200 runs). |
| Frontend CI | `.github/workflows/frontend-ci.yml` | install, lint, test, build | ~20-30 s. Same push + PR double firing (20 vs 13). |
| CodeQL | GitHub default setup (no file) | scans actions, JS/TS, Python | 43 runs in the window, including every Dependabot PR. |
| Dependabot | `.github/dependabot.yml` | weekly pip, npm, docker | 73 "Dependabot Updates" runs, 12 open Dependabot PRs and 12 `dependabot/*` branches. Each push re-triggers CI, CodeQL and the approval agent. |
| Cursor automation "Pull Request Router and Approver" | cursor.com/automations/ac2c984d-eee4-11f1-a83f-1254d1a6b4db | approves or routes PRs (`grok-4.6-medium-fast`) | 17 runs, 3-4 min each. It waits the full 3 minutes for a Cursor Bugbot check that never appears (Bugbot is not running here; the only bot comment on #43 is a Jazzberry "free trial has ended" notice), then approves anyway. Its latest run re-evaluated a Dependabot PR (#43) opened in July 2025. No `.cursor/approval-policies/` exist. |
| Cursor automation "Vulnerability Scanner" | cursor.com/automations/4e447424-e705-11f1-8a40-564e3474c41f | at-rest security review (`grok-4.6-high`) | 4 runs, ~6 min and ~200 steps each. The 2026-12-14 run found product code unchanged since 2026-11-30 and re-checked everything. No Slack tool is available to it, so its report only exists in the run transcript. |
| Cursor SCM-triggered agents ("Github actions failure") | Cursor dashboard | investigate failed workflow runs (`grok-4.7-high-fast`) | 2 runs, both on bot or stale branches. |
| Cursor cloud environment | Dashboard, Personal environment `926a1c3b-a1d7-11f1-b532-320a589b8025` | boots every agent | Base is a snapshot from 2025-07-07 with `agentCanUpdateSnapshot: true` and no `install`. Dependencies are rediscovered by every agent. |
| Other agents | GitHub apps | Copilot cloud agent and reviewer, OpenAI Codex, CodeRabbit | Five overlapping reviewers (Cursor approval, Copilot, CodeRabbit, CodeQL, Jazzberry). CodeRabbit left no review on the five most recent PRs checked (#137-#144). |
| Local | `Makefile`, `docker-compose.yml`, `devcontainer.json` | Docker-first workflow | `make test` ran `docker-compose exec app ...` but the service is `mcp_core`. `devcontainer.json` sits at the repo root (editors only read `.devcontainer/`) and names a nonexistent service `mcp`. `docker-compose.yml` mounts the Docker socket and `~/Desktop`, `~/Documents`. |
| Repo context | root directory | what agents index and read | 970 KB `repomix-output.xml`, a 156 KB chat export, six one-off merge-conflict scripts, a `.bak2` file and ten point-in-time summary documents at the root. |

Baseline verification: `black --check .` clean, 136 tests pass, 3 skip, 13 s
locally. `requirements-ci.txt` installs in ~12 s; `requirements.txt` pins 117
packages including torch, transformers and the D-Wave SDK, none of which the
tests import.

## Changes in this PR

- `scripts/check.sh` is the single verification entrypoint (`fast`, `ci`,
  `frontend`, `mcp`). It runs the same commands as CI. `make check`,
  `make check-ci` and `make test` call it; `make test` no longer needs Docker.
- `scripts/install-dev-deps.sh` installs only the CI stack plus the pinned
  TypeScript validator. `.cursor/environment.json` runs it as the cloud
  `install`, so it is baked into builds.
- `AGENTS.md` gives every agent the commands, the baseline and the rules that
  avoid wasted steps (do not install `requirements.txt`, do not wait for
  Bugbot, push once).
- `.cursorindexingignore` removes lockfiles, session summaries and archived
  ports from semantic indexing while leaving them readable.
- Removed dead weight: `repomix-output.xml`, `analyzers/pattern_detector.py.bak2`,
  the chat export, the unrelated course HTML and six one-off conflict/format
  scripts (none were imported or referenced by code or tests). `repomix-output.xml`
  and `*.bak*` are now gitignored.
- `.coderabbit.yaml`: poem, sequence diagrams, generated docstring/test PRs and
  five tools that duplicate CI (pylint, checkov, biome, languagetool) are off;
  lockfiles and archived directories are excluded from review.

## Needs a dashboard change (cannot be made from the repo)

1. **PR approval automation**: remove "Cursor Bugbot" from its configured
   signals, or enable Bugbot. Saves the 3-minute poll on every run. Restrict
   its trigger to non-Dependabot PRs or to opened/ready events instead of every
   push. A policy file in the repo cannot change this because the wait is part
   of the automation prompt.
2. **Vulnerability Scanner**: have it skip when `git diff <last scanned sha>..HEAD`
   touches no files outside `docs/`, `tests/` and lockfiles (its memory already
   stores the last scanned commit), run it monthly, and use a medium effort
   model. Connect Slack or it keeps reporting to nobody.
3. **SCM failure agents**: exclude `dependabot/**` branches.
4. **Environment**: the saved environment still uses the 2025-07-07 snapshot.
   Switch it to the committed `.cursor/environment.json` (no snapshot, `install`
   only) after one draft build; this PR did not trigger a build because builds
   can take long and the base image change is yours to approve.
5. **CodeQL default setup**: limit to pushes to `master` plus a weekly schedule.

## Phase 2: workflow and Dependabot edits, held for #141 and #144

Open PRs [#144](https://github.com/groupthinking/self-correcting-executor/pull/144)
and [#141](https://github.com/groupthinking/self-correcting-executor/pull/141)
rewrite `python-ci.yml`, `frontend-ci.yml` and `dependabot.yml`, and #144 adds
`tests/test_python_ci.py` asserting the workflow's shape. Existing
`tests/test_dependabot_test.py` also pins "three weekly ecosystems" and the
`3.10`/`3.11` matrix. Editing the same files here would conflict, so these are
proposed for after they merge:

- Add `concurrency: {group: ${{ github.workflow }}-${{ github.ref }}, cancel-in-progress: true}`
  and `timeout-minutes` to both workflows.
- Trigger `push` only on `master`; `pull_request` already covers branches
  (removes roughly half of all CI runs).
- Replace the inline steps with `scripts/check.sh ci` and `scripts/check.sh frontend`,
  and enable `cache: pip` / `cache: npm`.
- Run the full 3.10 + 3.11 matrix on `master`, one version on PRs, after
  confirming which check names the repository requires.
- Dependabot: monthly schedule, `groups` per ecosystem, `open-pull-requests-limit: 3`.
  This turns ~12 concurrent PRs into about three and cuts the CI, CodeQL and
  approval-agent runs each one triggers. Update the three assertions in
  `tests/test_dependabot_test.py` in the same PR.

## Findings outside this audit's scope

- The vulnerability scanner's open findings: a hardcoded xAI key in the tree
  (rotate it), unsandboxed `execute_code` and raw `database_query` in the
  FastMCP server, default compose mounting the Docker socket and home
  directories.
- Root-level `test_*.py` files use mock endpoints and are not collected by
  pytest (`testpaths = tests`).
- Three tests are skipped because they need a live QPU, an HTTP service or
  specific environment variables; `OPENAI_API_KEY`, `DWAVE_API_TOKEN` and
  `SERVICE_HEALTH_URL` are unset in the cloud environment.
