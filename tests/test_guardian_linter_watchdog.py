"""Exercise the watchdog with real filesystem changes and a local subprocess."""

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

import guardian_linter_watchdog as watchdog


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

    class StopPolling(Exception):
        pass

    polls = 0

    async def next_poll(delay):
        nonlocal polls
        polls += 1
        if polls == 1:
            assert not log.exists()
            for file in (source, excluded, text):
                later = file.stat().st_mtime + 5
                file.write_text("second\n", encoding="utf-8")
                os.utime(file, (later, later))
        elif polls == 3:
            raise StopPolling

    monkeypatch.setattr(
        watchdog,
        "asyncio",
        SimpleNamespace(
            sleep=next_poll, create_subprocess_exec=asyncio.create_subprocess_exec
        ),
    )
    with pytest.raises(StopPolling):
        await watchdog.watch_directory()
    assert log.read_text(encoding="utf-8").splitlines() == [str(source)]
