"""instance.sh.j2: per-model serve flags, env, numa and prewarm (ExaForge #17)."""
import json
import shutil
import subprocess

import pytest

from aegis.config import AegisConfig, ModelConfig

from tests.helpers import fake_nodes, run_launch, run_with_stubs

MODULE = "frameworks/2026.1.0"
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
    (inst,) = _launch(_ergo(), tmp_path, monkeypatch, frameworks_module=MODULE)
    script = inst["script"]
    assert "--pipeline-parallel-size 3 \\" in script
    assert "--tensor-parallel-size 4 \\" in script
    assert 'export ZE_AFFINITY_MASK="0,1,2,3,4,5,6,7,8,9,10,11"' in script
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


def test_frameworks_module_mode(tmp_path, monkeypatch):
    m = ModelConfig(model="openai/gpt-oss-120b", instances=2, tensor_parallel_size=4,
                    model_source="/flare/hub/models--openai--gpt-oss-120b")
    launched = _launch(m, tmp_path, monkeypatch, frameworks_module=MODULE)
    script = launched[1]["script"]
    assert f"module load {MODULE} || {{" in script
    assert "\nmodule load frameworks\n" not in script and "torchrun" not in script
    assert "conda_env" not in script
    assert 'export ZE_AFFINITY_MASK="4,5,6,7"' in script
    for line in ("export ZE_FLAT_DEVICE_HIERARCHY=FLAT", "unset ONEAPI_DEVICE_SELECTOR",
                 "export CCL_PROCESS_LAUNCHER=None", "export VLLM_WORKER_MULTIPROC_METHOD=spawn",
                 'export VLLM_CACHE_ROOT="/tmp/vllm_cache_8001"', "export HF_HUB_OFFLINE=1",
                 "load_harmony_encoding"):
        assert line in script
    # The module must be loaded before Aegis overrides its CCL_PROCESS_LAUNCHER=pmix.
    assert script.index(f"module load {MODULE}") < script.index("export CCL_PROCESS_LAUNCHER=None")


def test_module_mode_stays_online_without_local_weights(tmp_path, monkeypatch):
    (inst,) = _launch(ModelConfig(model="m"), tmp_path, monkeypatch, frameworks_module=MODULE)
    assert "HF_HUB_OFFLINE" not in inst["script"]


@pytest.mark.parametrize("mode", [
    {"conda_env": "/x/env.tar.gz"}, {"frameworks_module": MODULE},
    {"apptainer_image": "/x/vllm.sif"}, {},
])
def test_no_hard_coded_stack_paths(tmp_path, monkeypatch, mode):
    (inst,) = _launch(ModelConfig(model="m", tensor_parallel_size=4), tmp_path, monkeypatch, **mode)
    assert "/opt/aurora" not in inst["script"]


def test_module_mode_stages_no_env():
    from aegis.launcher import stage_conda_env
    from unittest.mock import patch
    with patch("aegis.launcher.subprocess.run") as run:
        assert stage_conda_env(AegisConfig(frameworks_module=MODULE)) is None
    run.assert_not_called()


def test_bench_uses_the_pinned_module():
    from aegis.scheduler import generate_pbs_script
    cfg = AegisConfig(account="A", bench=True, frameworks_module=MODULE, models=[ModelConfig(model="m")])
    assert f"    --frameworks-module {MODULE}\n)" in generate_pbs_script(cfg, run_dir="/run")


@needs_bash
def test_extra_args_numbers_and_spaced_options(tmp_path, monkeypatch):
    # Unquoted YAML numbers, and "--flag value" items, rendered fine on main.
    m = ModelConfig(model="m", tensor_parallel_size=4, extra_vllm_args=[
        "--max-model-len", 4096, "--seed", 0, "--gpu-memory-utilization", 0.9,
        "--max-num-seqs 64", "--compilation-config", GRAPHS])
    (inst,) = _launch(m, tmp_path / "launch", monkeypatch)
    argv = run_with_stubs(inst["script"], tmp_path)["argv"]
    tail = argv[argv.index("--max-model-len"):]
    assert tail == ["--max-model-len", "4096", "--seed", "0", "--gpu-memory-utilization", "0.9",
                    "--max-num-seqs", "64", "--compilation-config", GRAPHS]


@needs_bash
def test_paths_with_spaces_reach_vllm_as_one_argument(tmp_path, monkeypatch):
    # Copilot review on PR #7: the served checkpoint path was interpolated
    # unquoted, so "/models/Ergo v2" reached vLLM as two arguments.
    ckpt = tmp_path / "lus models" / "Ergo v2"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}")
    m = ModelConfig(model="ergo chat", model_source=str(ckpt), stage_weights=False)
    (inst,) = _launch(m, tmp_path / "launch", monkeypatch)
    run = run_with_stubs(inst["script"], tmp_path)
    assert run["argv"][:2] == ["serve", str(ckpt)]
    assert run["argv"][run["argv"].index("--served-model-name") + 1] == "ergo chat"


@needs_bash
def test_hub_cache_path_is_exported_verbatim(tmp_path, monkeypatch):
    # Double quotes kept spaces but expanded "$x"; the value must arrive verbatim.
    tree = tmp_path / "shared $x hub" / "models--org--m"
    (tree / "snapshots").mkdir(parents=True)
    m = ModelConfig(model="org/m", model_source=str(tree), stage_weights=False)
    (inst,) = _launch(m, tmp_path / "launch", monkeypatch)
    run = run_with_stubs(inst["script"], tmp_path)
    assert run["env"]["HF_HUB_CACHE"] == str(tree.parent)


@needs_bash
def test_dtype_is_shell_quoted_even_unvalidated(tmp_path, monkeypatch):
    # Rendering must not depend on validation: launch_instances() takes any config.
    m = ModelConfig(model="m", tensor_parallel_size=4, dtype="$(printf injected)")
    (inst,) = _launch(m, tmp_path / "launch", monkeypatch)
    argv = run_with_stubs(inst["script"], tmp_path)["argv"]
    assert argv[argv.index("--dtype") + 1] == "$(printf injected)"


@needs_bash
def test_apptainer_image_name_is_not_shell_syntax(tmp_path, monkeypatch):
    # Copilot review on PR #7 (P1): the image basename was interpolated
    # unquoted, so "$(...)" in a configured path ran when the instance started.
    (inst,) = _launch(ModelConfig(model="m", tensor_parallel_size=4), tmp_path / "launch", monkeypatch,
                      apptainer_image="/images/vllm$(printf INJECTED).sif")
    run = run_with_stubs(inst["script"], tmp_path)
    assert run["apptainer"][:2] == ["exec", "/tmp/vllm$(printf INJECTED).sif"]
    assert run["argv"][:2] == ["serve", "m"]


def test_bench_apptainer_image_is_quoted_in_the_pbs_script():
    from aegis.scheduler import generate_pbs_script
    cfg = AegisConfig(account="A", bench=True, apptainer_image="/images/vllm$(printf INJECTED).sif",
                      models=[ModelConfig(model="m")])
    assert "    --apptainer-image '/tmp/vllm$(printf INJECTED).sif'\n" in generate_pbs_script(cfg, run_dir="/run")
