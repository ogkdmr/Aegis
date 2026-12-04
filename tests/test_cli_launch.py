"""aegis launch: the order of its steps, and what the skip flags skip."""
from unittest.mock import patch

import pytest

from aegis import cli
from aegis.staging import StagePlan, StagingError


def _run(tmp_path, *flags, plan_error=None, config="models:\n  - model: m\n"):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(config)
    calls = []

    def step(name, result=None):
        def f(*args, **kwargs):
            calls.append(name)
            if name == "plan_staging" and plan_error:
                raise plan_error
            return result
        return f

    with patch.object(cli.shutil, "which", return_value="/usr/bin/mpiexec"), \
         patch.object(cli, "_check_gated_models"), \
         patch.object(cli, "download_missing_weights", side_effect=step("download")), \
         patch.object(cli, "plan_staging", side_effect=step("plan_staging", StagePlan())), \
         patch.object(cli, "check_capacity", side_effect=step("check_capacity", ["/tmp (tmpfs): ..."])), \
         patch.object(cli, "stage_conda_env", side_effect=step("stage_conda_env")), \
         patch.object(cli, "stage_apptainer_image", side_effect=step("stage_apptainer_image")), \
         patch.object(cli, "preflight_env", side_effect=step("preflight_env")), \
         patch.object(cli, "stage_weights", side_effect=step("stage_weights", 1.0)), \
         patch.object(cli, "launch_instances", side_effect=step("launch_instances")):
        cli.main(["launch", "--config", str(cfg), *flags])
    return calls


def test_capacity_is_checked_before_copying_and_env_before_weights(tmp_path):
    assert _run(tmp_path) == [
        "download", "plan_staging", "check_capacity", "stage_conda_env",
        "stage_apptainer_image", "preflight_env", "stage_weights", "launch_instances",
    ]


def test_skip_staging_still_preflights(tmp_path):
    assert _run(tmp_path, "--skip-staging") == ["preflight_env", "launch_instances"]


def test_skip_preflight(tmp_path):
    assert "preflight_env" not in _run(tmp_path, "--skip-preflight")


def test_staging_error_exits_before_any_copy(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_:
        _run(tmp_path, plan_error=StagingError("model weights do not fit on the node"))
    assert exit_.value.code == 1
    assert "do not fit" in capsys.readouterr().err


# --- regressions from the first node validation (Ergo-Aurora-Deploy job 9158862) ----------

def _cfg(tmp_path, model_source=None):
    cfg = tmp_path / "c.yaml"
    src = f"\n    model_source: {model_source}" if model_source else ""
    cfg.write_text(f"models:\n  - model: ergo{src}\n")
    from aegis.config import _normalize_models, load_config

    config = load_config(str(cfg))
    _normalize_models(config)
    return config


def test_gated_check_skips_local_checkpoints(tmp_path, monkeypatch):
    """A served name like 'ergo' is not a Hub repo: asking the Hub about it from a compute
    node (no internet) hung for ~9 min before preflight."""
    ckpt = tmp_path / "Ergo"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    calls = []  # recorded, not raised: _check_gated_models swallows exceptions
    with patch("huggingface_hub.model_info", side_effect=lambda *a, **k: calls.append(a)):
        cli._check_gated_models(_cfg(tmp_path, ckpt))
    assert calls == []


def test_gated_check_is_bounded(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    seen = {}

    def fake_model_info(repo_id, **kwargs):
        seen.update(kwargs)
        raise OSError("offline")

    with patch("huggingface_hub.model_info", side_effect=fake_model_info):
        cli._check_gated_models(_cfg(tmp_path))
    assert 0 < seen.get("timeout", 1e9) <= 15


def test_launch_fails_fast_without_mpiexec(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("models:\n  - model: m\n")
    with patch.object(cli.shutil, "which", return_value=None), \
         patch.object(cli, "_check_gated_models", side_effect=AssertionError("ran a slow step first")), \
         pytest.raises(SystemExit) as exit_:
        cli.main(["launch", "--config", str(cfg)])
    assert exit_.value.code == 1
    err = capsys.readouterr().err
    assert "mpiexec" in err and "module" in err


@pytest.mark.parametrize("command", ["launch", "submit"])
@pytest.mark.parametrize("streams,warned", [(8, False), (16, True)])
def test_more_streams_than_aurora_takes_get_a_warning(tmp_path, monkeypatch, capsys, command, streams, warned):
    # Aurora job 9159963: 16 concurrent broadcasts failed to start ("CXI alloc
    # failed ... no LE pools available"), while 8 worked (job 9159878). Other
    # systems may take more, so it is a warning, not an error.
    config = f"stage_streams: {streams}\nmodels:\n  - model: m\n"
    if command == "launch":
        assert _run(tmp_path, config=config)[-1] == "launch_instances"  # it still runs
    else:
        (tmp_path / "c.yaml").write_text(config)
        monkeypatch.chdir(tmp_path)
        with patch.object(cli, "_check_gated_models"):
            cli.main(["submit", "--config", str(tmp_path / "c.yaml"), "--account", "A", "--dry-run"])
    err = capsys.readouterr().err
    assert ("Warning: stage_streams 16" in err and "no LE pools available" in err) == warned
