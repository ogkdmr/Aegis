"""instance.sh.j2: per-model serve flags, env, numa and prewarm (ExaForge #17)."""
import json
import shutil
import subprocess

import pytest

from aegis.config import AegisConfig, ModelConfig

from tests.helpers import fake_nodes, run_launch, run_with_stubs

GRAPHS = '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _ergo(**overrides) -> ModelConfig:
    settings = dict(
        model="ergo",
        tensor_parallel_size=4,
        pipeline_parallel_size=3,
        env={"PYTHONPATH": "/home/user/ergo/plugin", "VLLM_XPU_ENABLE_XPU_GRAPH": "1"},
        enforce_eager=False,
        dtype=None,
        trust_remote_code=False,
        numa="none",
        prewarm=[],
        extra_vllm_args=["--tool-call-parser", "ergo", "--compilation-config", GRAPHS],
    )
    settings.update(overrides)
    return ModelConfig(**settings)


def _launch(model: ModelConfig, tmp_path, monkeypatch, **config):
    cfg = AegisConfig(models=[model], **config)
    return run_launch(cfg, fake_nodes(cfg.nodes_needed), tmp_path, monkeypatch)["launched"]


def test_ergo_flags_env_and_mask(tmp_path, monkeypatch):
    (inst,) = _launch(_ergo(), tmp_path, monkeypatch)
    script = inst["script"]
    assert "--pipeline-parallel-size 3 \\" in script
    assert "--tensor-parallel-size 4 \\" in script
    assert 'export ZE_AFFINITY_MASK="0,1,2,3,4,5,6,7,8,9,10,11"' not in script  # legacy mode has no mask
    for absent in ("--enforce-eager", "--dtype", "--trust-remote-code", "numactl", "load_harmony_encoding"):
        assert absent not in script
    assert "export PYTHONPATH=/home/user/ergo/plugin\n" in script
    assert "export VLLM_XPU_ENABLE_XPU_GRAPH=1\n" in script
    assert f"    '{GRAPHS}' \\" in script
    assert inst["cmd"][1:3] == ["--cpu-bind", "none"]


def test_env_is_exported_after_aegis_defaults(tmp_path, monkeypatch):
    m = _ergo(env={"CCL_PROCESS_LAUNCHER": "pmix", "ODD": "a b'c"})
    (inst,) = _launch(m, tmp_path, monkeypatch, conda_env="/x/env.tar.gz")
    script = inst["script"]
    assert script.index("export CCL_PROCESS_LAUNCHER=None") < script.index("export CCL_PROCESS_LAUNCHER=pmix")
    assert "export ODD='a b'\"'\"'c'" in script
    assert script.index("export ODD=") < script.index("vllm serve")


def test_defaults_keep_numactl_and_flags(tmp_path, monkeypatch):
    (inst,) = _launch(ModelConfig(model="m", tensor_parallel_size=4), tmp_path, monkeypatch)
    script = inst["script"]
    assert "numactl --cpunodebind=0 --membind=0 vllm serve m \\" in script
    for flag in ("--dtype bfloat16", "--enforce-eager", "--trust-remote-code"):
        assert flag in script
    assert "--pipeline-parallel-size" not in script
    assert "--cpu-bind" not in inst["cmd"]


def test_custom_dtype(tmp_path, monkeypatch):
    (inst,) = _launch(_ergo(dtype="float16"), tmp_path, monkeypatch)
    assert "    --dtype float16 \\" in inst["script"]


@pytest.mark.parametrize("prewarm,expected", [(["harmony"], True), ([], False)])
def test_prewarm_follows_the_setting(tmp_path, monkeypatch, prewarm, expected):
    m = ModelConfig(model="m", tensor_parallel_size=4, prewarm=prewarm)
    (inst,) = _launch(m, tmp_path, monkeypatch, conda_env="/x/env.tar.gz")
    assert ("load_harmony_encoding" in inst["script"]) is expected
    assert ("TIKTOKEN_CACHE_DIR" in inst["script"]) is expected


def test_apptainer_serve_line_keeps_its_flags(tmp_path, monkeypatch):
    # The original template left a blank line after `vllm serve ... \`, which
    # ended the command and dropped every flag in apptainer mode.
    (inst,) = _launch(ModelConfig(model="m", tensor_parallel_size=4), tmp_path, monkeypatch,
                      apptainer_image="/images/vllm.sif")
    assert "apptainer exec /tmp/vllm.sif vllm serve m \\\n    --dtype bfloat16 \\" in inst["script"]


@needs_bash
@pytest.mark.parametrize("model", [ModelConfig(model="m", tensor_parallel_size=4), _ergo()])
def test_rendered_scripts_are_valid_bash(tmp_path, monkeypatch, model):
    (inst,) = _launch(model, tmp_path, monkeypatch)
    check = subprocess.run(["bash", "-n"], input=inst["script"], text=True, capture_output=True)
    assert check.returncode == 0, check.stderr


@needs_bash
def test_ergo_vllm_argv(tmp_path, monkeypatch):
    (inst,) = _launch(_ergo(), tmp_path / "launch", monkeypatch)
    run = run_with_stubs(inst["script"], tmp_path)
    assert run["returncode"] == 0, run["stderr"]
    argv = run["argv"]
    assert argv[:2] == ["serve", "ergo"]
    assert argv[argv.index("--pipeline-parallel-size") + 1] == "3"
    assert json.loads(argv[argv.index("--compilation-config") + 1])["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert "--enforce-eager" not in argv
    assert run["env"]["PYTHONPATH"] == "/home/user/ergo/plugin"
    assert run["env"]["VLLM_XPU_ENABLE_XPU_GRAPH"] == "1"
