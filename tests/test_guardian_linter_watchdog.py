"""Exercise the watchdog with real filesystem changes and a local subprocess."""

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

import guardian_linter_watchdog as watchdog


async def _watch_edits(monkeypatch, *edits):
    """Apply edits between real scans without waiting for the poll timer."""

    class StopPolling(Exception):
        pass

    pending = iter(edits)

    async def next_poll(delay):
        edit = next(pending, None)
        if edit is None:
            raise StopPolling
        edit()

    monkeypatch.setattr(
        watchdog,
        "asyncio",
        SimpleNamespace(
            sleep=next_poll, create_subprocess_exec=asyncio.create_subprocess_exec
        ),
    )
    with pytest.raises(StopPolling):
        await watchdog.watch_directory()


def _edit(file, text):
    later = file.stat().st_mtime + 5
    file.write_text(text, encoding="utf-8")
    os.utime(file, (later, later))


@pytest.mark.asyncio
async def test_watchdog_only_lints_modified_python_files(tmp_path, monkeypatch):
    source = tmp_path / "changed file.py"
    excluded = tmp_path / "node_modules" / "ignored.py"
    excluded.parent.mkdir()
    text = tmp_path / "notes.txt"
    log = tmp_path / "invocations.txt"
    for file in (source, excluded, text):
        file.write_text("first\n", encoding="utf-8")

    monkeypatch.setattr(watchdog, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        watchdog,
        "LINT_COMMAND",
        [
            sys.executable,
            "-c",
            "import sys\nwith open(sys.argv[1], 'a', encoding='utf-8') as f: print(sys.argv[2], file=f)",
            str(log),
        ],
    )

    def modify():
        assert not log.exists()
        for file in (source, excluded, text):
            _edit(file, "second\n")

    await _watch_edits(monkeypatch, modify, lambda: None)
    assert log.read_text(encoding="utf-8").splitlines() == [str(source)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, expected",
    [
        ("print('clean run')", None),
        ("print('example.py:1:8: E0602: Undefined variable')", "E0602"),
        ("sys.stderr.buffer.write(b'configuration error\\xff')", "configuration error"),
    ],
)
async def test_watchdog_reports_linter_diagnostics(
    tmp_path, monkeypatch, caplog, code, expected
):
    source = tmp_path / "example.py"
    source.touch()
    monkeypatch.setattr(watchdog, "PROJECT_ROOT", tmp_path)
    command = f"import sys\n{code}\nsys.exit({2 if expected else 0})"
    monkeypatch.setattr(watchdog, "LINT_COMMAND", [sys.executable, "-c", command])

    await watchdog.run_linter(source)

    if expected:
        assert expected in caplog.text
        assert "example.py" in caplog.text
    else:
        assert not caplog.records


@pytest.mark.asyncio
async def test_unavailable_linter_is_reported_and_next_edit_runs(
    tmp_path, monkeypatch, caplog
):
    source = tmp_path / "example.py"
    source.write_text("before = 0\n", encoding="utf-8")
    monkeypatch.setattr(watchdog, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(watchdog, "LINT_COMMAND", [str(tmp_path / "missing-pylint")])
    marker = tmp_path / "invocation.txt"

    def recover():
        monkeypatch.setattr(
            watchdog,
            "LINT_COMMAND",
            [
                sys.executable,
                "-c",
                "from pathlib import Path\nimport sys\n"
                "Path(sys.argv[1]).write_text(Path(sys.argv[2]).read_text())",
                str(marker),
            ],
        )
        _edit(source, "after = 2\n")

    await _watch_edits(monkeypatch, lambda: _edit(source, "after = 1\n"), recover)
    assert any(
        record.levelname == "ERROR"
        and "missing-pylint" in record.getMessage()
        and "example.py" in record.getMessage()
        for record in caplog.records
    )
    assert marker.read_text() == "after = 2\n"
