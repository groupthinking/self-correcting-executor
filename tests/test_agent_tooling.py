"""Keep the agent/cloud tooling consistent with the files it points at."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("scripts/check.sh", "scripts/install-dev-deps.sh")


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_are_executable_and_pass_bash_syntax_check(script):
    path = ROOT / script
    assert os.access(path, os.X_OK), f"{script} must be executable"
    subprocess.run(["bash", "-n", str(path)], check=True)


def test_check_script_rejects_unknown_mode():
    result = subprocess.run(
        [str(ROOT / "scripts/check.sh"), "bogus"], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "usage:" in result.stderr


def test_cloud_environment_installs_with_the_committed_script():
    config = json.loads((ROOT / ".cursor/environment.json").read_text())
    assert set(config) <= {"install", "start", "build", "image", "user"}
    script = re.search(r"scripts/[\w.-]+\.sh", config["install"])
    assert script and (ROOT / script.group()).is_file()


def test_install_script_does_not_pull_the_full_requirements_by_default():
    text = (ROOT / "scripts/install-dev-deps.sh").read_text()
    assert "-r requirements-ci.txt" in text
    lines = text.splitlines()
    full = lines.index('  python3 -m pip install "${PIP_FLAGS[@]}" -r requirements.txt')
    assert lines[full - 1] == 'if [[ "$WITH_FULL" == "1" ]]; then'


def test_makefile_targets_reuse_the_check_script():
    makefile = (ROOT / "Makefile").read_text()
    assert "scripts/check.sh fast" in makefile
    assert "scripts/check.sh ci" in makefile
    assert "docker-compose exec app" not in makefile


def test_agents_md_documents_commands_and_cloud_section():
    text = (ROOT / "AGENTS.md").read_text()
    assert "## Cursor Cloud specific instructions" in text
    assert "scripts/check.sh" in text
    for linked in re.findall(r"\]\((docs/[^)]+)\)", text):
        assert (ROOT / linked).is_file(), f"AGENTS.md links to missing {linked}"


def test_removed_generated_artifacts_stay_ignored():
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    assert "repomix-output.xml" in ignored
    assert "*.bak" in ignored
    assert not (ROOT / "repomix-output.xml").exists()


def test_indexing_ignore_only_names_existing_paths():
    for line in (ROOT / ".cursorindexingignore").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "*" in line:
            continue
        assert (ROOT / line).exists(), f".cursorindexingignore lists missing {line}"


def test_coderabbit_config_is_valid_yaml_with_noise_disabled():
    config = yaml.safe_load((ROOT / ".coderabbit.yaml").read_text())
    reviews = config["reviews"]
    assert reviews["poem"] is False
    assert reviews["finishing_touches"]["docstrings"]["enabled"] is False
    assert "!**/package-lock.json" in reviews["path_filters"]
