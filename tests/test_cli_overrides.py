"""Model-level CLI flags must reach the model entries of a loaded config."""
from unittest.mock import patch

import pytest
import yaml

from aegis import cli

from tests.helpers import REPO_ROOT


def _submit_dry_run(tmp_path, monkeypatch, capsys, *argv) -> str:
    monkeypatch.chdir(tmp_path)
    with patch.object(cli, "_check_gated_models"):
        cli.main(["submit", "--dry-run", *argv])
    return capsys.readouterr().out


def _embedded_models(script: str) -> list[dict]:
    body = script.split("<< 'AEGIS_CONFIG_EOF'\n", 1)[1].split("AEGIS_CONFIG_EOF", 1)[0]
    return yaml.safe_load(body)["models"]


def test_pipeline_parallel_override_resizes_a_loaded_config(tmp_path, monkeypatch, capsys):
    # Copilot review on PR #7: `--config configs/ergo.yaml --pipeline-parallel-size 6`
    # still asked for one node and rendered PP=3.
    script = _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(REPO_ROOT / "configs" / "ergo.yaml"),
                             "--pipeline-parallel-size", "6")
    assert "#PBS -l select=2\n" in script
    assert _embedded_models(script)[0]["pipeline_parallel_size"] == 6


def test_model_overrides_apply_to_the_single_entry(tmp_path, monkeypatch, capsys):
    script = _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(REPO_ROOT / "configs" / "gpt_oss_module.yaml"),
                             "--instances", "6", "--tensor-parallel-size", "2",
                             "--extra-vllm-args=--max-model-len=8192")
    (model,) = _embedded_models(script)
    assert (model["instances"], model["tensor_parallel_size"]) == (6, 2)
    assert model["extra_vllm_args"] == ["--max-model-len=8192"]  # replaces the config's list
    assert "#PBS -l select=1\n" in script  # 6 x 2 tiles fit one node


def test_model_overrides_are_rejected_for_several_models(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "two.yaml"
    cfg.write_text("account: A\nmodels:\n  - model: a\n  - model: b\n")
    with pytest.raises(SystemExit) as exit_:
        _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(cfg), "--instances", "2")
    assert exit_.value.code == 1
    assert "--instances applies to a single model, but the config lists 2" in capsys.readouterr().err


def test_global_flags_still_work_with_several_models(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "two.yaml"
    cfg.write_text("account: A\nmodels:\n  - model: a\n  - model: b\n")
    script = _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(cfg), "--walltime", "00:20:00")
    assert "#PBS -l walltime=00:20:00\n" in script


def test_cli_startup_timeout_wins_over_a_top_level_one(tmp_path, monkeypatch, capsys):
    # Copilot review on PR #7: a single-model YAML copied its top-level
    # startup_timeout into the model entry, whose value the launch prefers,
    # so --startup-timeout changed only the unused global.
    cfg = tmp_path / "one.yaml"
    cfg.write_text("account: A\nmodel: org/m\nstartup_timeout: 600\n")
    script = _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(cfg), "--startup-timeout", "1800")
    body = script.split("<< 'AEGIS_CONFIG_EOF'\n", 1)[1].split("AEGIS_CONFIG_EOF", 1)[0]
    embedded = yaml.safe_load(body)
    assert embedded["startup_timeout"] == 1800
    assert "startup_timeout" not in embedded["models"][0]


def test_model_settings_wait_for_a_model_name_from_the_cli(tmp_path, monkeypatch, capsys):
    # Copilot review on PR #7: a defaults YAML without `model:` lost its model
    # settings when --model supplied the name (staging on, bfloat16, harmony).
    cfg = tmp_path / "defaults.yaml"
    cfg.write_text("account: A\nstage_weights: false\ndtype: null\nprewarm: []\ninstances: 2\n")
    script = _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(cfg), "--model", "org/m")
    (model,) = _embedded_models(script)
    assert model == {"model": "org/m", "instances": 2, "stage_weights": False, "dtype": None, "prewarm": []}


def test_model_settings_without_any_model_name_are_an_error(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "defaults.yaml"
    cfg.write_text("account: A\ndtype: null\n")
    with pytest.raises(SystemExit) as exit_:
        _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(cfg))
    assert exit_.value.code == 1
    assert "pass --model or set model:" in capsys.readouterr().err


@pytest.mark.parametrize("tp,pp,cli_pp,nodes", [(6, 3, "2", 1), (4, 5, "6", 2)])
def test_cli_flags_can_fix_a_layout_the_file_alone_gets_wrong(tmp_path, monkeypatch, capsys, tp, pp, cli_pp, nodes):
    # Copilot review on PR #7: load_config() validated the file before the
    # CLI overrides were merged, so TP=6 x PP=3 (18 tiles) was rejected even
    # with --pipeline-parallel-size 2 (12 tiles, valid).
    cfg = tmp_path / "bad_alone.yaml"
    cfg.write_text(f"account: A\nmodels:\n  - model: m\n    tensor_parallel_size: {tp}\n    pipeline_parallel_size: {pp}\n")
    script = _submit_dry_run(tmp_path, monkeypatch, capsys, "--config", str(cfg), "--pipeline-parallel-size", cli_pp)
    assert f"#PBS -l select={nodes}\n" in script
    assert _embedded_models(script)[0]["pipeline_parallel_size"] == int(cli_pp)


def test_library_callers_of_load_config_are_still_validated(tmp_path):
    from aegis.config import load_config
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("models:\n  - model: m\n    tensor_parallel_size: 6\n    pipeline_parallel_size: 3\n")
    with pytest.raises(ValueError, match="multiple of 12"):
        load_config(cfg)
