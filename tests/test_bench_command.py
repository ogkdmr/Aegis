"""aegis bench: the per-rank shell command must keep paths as data."""
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aegis import cli

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _inner_command(tmp_path, monkeypatch, *flags) -> str:
    """The `bash -c` string that each benchmark rank runs."""
    monkeypatch.setenv("PBS_O_WORKDIR", str(tmp_path))
    endpoints = tmp_path / "endpoints.txt"
    endpoints.write_text("x1000c0s0b0n0:8000\n")
    with patch.object(cli.subprocess, "run", return_value=MagicMock(returncode=0)) as run:
        cli.main(["bench", "--model", "m", "--endpoints-file", str(endpoints), *flags])
    cmd = run.call_args.args[0]
    return cmd[cmd.index("-c") + 1]


def _run_stubbed(tmp_path, command: str) -> Path:
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name in ("apptainer", "vllm"):
        (stubs / name).write_text(f'#!/bin/bash\nprintf "%s\\\\0" "$@" > "{tmp_path}/{name}.argv"\n')
        (stubs / name).chmod(0o755)
    subprocess.run(["bash", "-c", command], cwd=tmp_path, env={"PATH": f"{stubs}:/usr/bin:/bin"},
                   capture_output=True, text=True, timeout=30)
    return tmp_path


@needs_bash
def test_apptainer_image_basename_is_quoted_for_the_rank_shell(tmp_path, monkeypatch):
    # Copilot review on PR #7 (P1): the basename was re-interpolated unquoted
    # into the ranks' `bash -c`, so this name ran `touch MARKER`.
    image = "/images/evil;touch${IFS}MARKER;#"
    out = _run_stubbed(tmp_path, _inner_command(tmp_path, monkeypatch, "--apptainer-image", image))
    assert not (out / "MARKER").exists()
    argv = (out / "apptainer.argv").read_text().split("\0")
    assert argv[:2] == ["exec", "/tmp/evil;touch${IFS}MARKER;#"]


def test_conda_env_path_is_quoted_for_the_rank_shell(tmp_path, monkeypatch):
    inner = _inner_command(tmp_path, monkeypatch, "--conda-env", "/tmp/conda env;id")
    assert inner.startswith("source '/tmp/conda env;id/bin/activate' && ")
