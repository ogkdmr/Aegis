"""aegis launch: the order of its steps, and what the skip flags skip."""
from unittest.mock import patch

import pytest

from aegis import cli
from aegis.staging import StagePlan, StagingError


def _run(tmp_path, *flags, plan_error=None):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("models:\n  - model: m\n")
    calls = []

    def step(name, result=None):
        def f(*args, **kwargs):
            calls.append(name)
            if name == "plan_staging" and plan_error:
                raise plan_error
            return result
        return f

    with patch.object(cli, "_check_gated_models"), \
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
