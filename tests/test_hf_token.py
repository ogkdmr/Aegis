"""hf_token must never be written into generated files (ExaForge #14)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aegis.cli import main
from aegis.config import AegisConfig, ModelConfig, config_to_yaml
from aegis.scheduler import generate_pbs_script, submit_job

TOKEN = "hf_not_a_real_token_123"


def _config() -> AegisConfig:
    return AegisConfig(account="A", hf_token=TOKEN, models=[ModelConfig(model="m")])


def test_token_not_in_embedded_config():
    assert TOKEN not in config_to_yaml(_config())
    assert "hf_token" not in config_to_yaml(_config())


def test_token_not_in_pbs_script():
    assert TOKEN not in generate_pbs_script(_config(), run_dir="/run")


def test_submit_job_forwards_token_through_qsub_environment(tmp_path):
    result = MagicMock(returncode=0, stdout="123.pbs\n")
    with patch("aegis.scheduler.subprocess.run", return_value=result) as run:
        assert submit_job("#!/bin/bash\n", hf_token=TOKEN, run_dir=tmp_path) == "123.pbs"
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-v") + 1] == "HF_TOKEN"
    assert not any(TOKEN in part for part in cmd)
    assert run.call_args.kwargs["env"]["HF_TOKEN"] == TOKEN
    assert TOKEN not in Path(cmd[-1]).read_text()


def test_submit_job_without_token_uses_inherited_environment(tmp_path):
    result = MagicMock(returncode=0, stdout="123.pbs\n")
    with patch("aegis.scheduler.subprocess.run", return_value=result) as run:
        submit_job("#!/bin/bash\n", run_dir=tmp_path)
    assert "-v" not in run.call_args.args[0]
    assert run.call_args.kwargs["env"] is None


def test_cmd_submit_forwards_config_token(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"account: A\nhf_token: {TOKEN}\nmodels:\n  - model: m\n")
    with patch("aegis.cli.submit_job", return_value="1.pbs") as submit:
        main(["submit", "--config", str(cfg)])
    script = submit.call_args.args[0]
    assert TOKEN not in script
    assert submit.call_args.kwargs["hf_token"] == TOKEN
    written = list((tmp_path / "local_runs").rglob("*"))
    assert all(TOKEN not in p.read_text() for p in written if p.is_file())


def test_remote_submit_sends_the_token_on_stdin_only(capsys):
    # Copilot review on PR #7: `qsub -v HF_TOKEN=<value>` put the secret in the
    # ssh argv (visible in ps on both hosts) and in the verbose log.
    from aegis import scheduler

    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return MagicMock(returncode=0, stdout="123.pbs\n", stderr="")

    ssh = scheduler.SSHConnection("user@aurora.alcf.anl.gov")
    scheduler.set_verbose(True)
    try:
        with patch.object(scheduler.subprocess, "run", side_effect=run):
            assert scheduler.submit_job_remote("#!/bin/bash\n", ssh, hf_token=TOKEN) == "123.pbs"
    finally:
        scheduler.set_verbose(False)
    assert all(TOKEN not in part for cmd, _ in calls for part in cmd)
    (qsub_cmd, qsub_kwargs), = [(c, k) for c, k in calls if any("qsub" in part for part in c)]
    assert "qsub -v HF_TOKEN ~/." in qsub_cmd[-1]  # passed by name
    assert qsub_kwargs["input"] == TOKEN + "\n"     # value on the SSH session's stdin
    assert TOKEN not in capsys.readouterr().err


@pytest.mark.parametrize("name", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"])
def test_token_in_a_model_env_is_rejected(tmp_path, name):
    # Copilot review on PR #7: env values are written verbatim into the PBS
    # script's embedded config and into every instance script.
    from aegis.config import load_config
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"account: A\nmodels:\n  - model: m\n    env: {{{name}: {TOKEN}}}\n")
    with pytest.raises(ValueError, match="never written into generated files"):
        load_config(cfg)
