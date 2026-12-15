"""Check the required GitHub Actions job against each Python matrix result."""

from pathlib import Path
import subprocess

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/python-ci.yml"


def test_required_check_runs_for_every_pull_request():
    """Even docs, Dependabot config and frontend changes need the actions check."""
    # BaseLoader keeps the GitHub Actions key "on" as a string.
    triggers = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["on"]
    assert triggers["pull_request"] in ("", {})


@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped", ""])
def test_required_check_propagates_python_matrix_result(result, tmp_path):
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["actions"]
    assert job["needs"] == "lint-test"
    assert job["if"] == "always()"
    assert not job.get("continue-on-error")
    step = next(s for s in job["steps"] if s["name"] == "Check lint-test results")
    assert not step.get("continue-on-error")
    assert "if" not in step

    process = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={"MATRIX_RESULT": result},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert process.returncode == (0 if result == "success" else 1), process.stderr
    if result != "success":
        assert "::error::" in process.stdout
        assert (result or "no result") in process.stdout
    assert step["env"]["MATRIX_RESULT"] == "${{ needs.lint-test.result }}"
