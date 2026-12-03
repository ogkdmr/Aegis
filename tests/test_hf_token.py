"""hf_token must never be written into generated files (ExaForge #14)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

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
