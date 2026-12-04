"""Config schema: defaults, parsing, validation and the YAML round-trip."""
import textwrap
from types import SimpleNamespace

import pytest
import yaml

from aegis.config import (
    AegisConfig,
    ModelConfig,
    config_to_yaml,
    load_config,
    merge_cli_args,
    validate_config,
    _normalize_models,
)

ERGO_YAML = """\
account: ModCon
frameworks_module: frameworks/2026.1.0
startup_timeout: 2400
models:
  - model: ergo
    model_source: /lus/flare/projects/ModCon/ogokdemir/models/Ergo
    instances: 1
    tensor_parallel_size: 4
    pipeline_parallel_size: 3
    env: {PYTHONPATH: /home/ogokdemir/ergo/plugin, VLLM_XPU_ENABLE_XPU_GRAPH: "1"}
    enforce_eager: false
    dtype: bfloat16
    trust_remote_code: true
    numa: socket0
    prewarm: [harmony]
    startup_timeout: 1800
    extra_vllm_args: [--enable-auto-tool-choice, --tool-call-parser, ergo]
"""


def _write(tmp_path, text: str):
    path = tmp_path / "config.yaml"
    path.write_text(textwrap.dedent(text))
    return path


def test_model_defaults_reproduce_todays_launch():
    m = ModelConfig(model="m")
    assert m.pipeline_parallel_size == 1
    assert m.env == {}
    assert m.enforce_eager is True
    assert m.dtype == "bfloat16"
    assert m.trust_remote_code is True
    assert m.numa == "socket0"
    assert m.prewarm == ["harmony"]
    assert m.startup_timeout is None
    assert m.stage_weights is True


def test_global_defaults():
    c = AegisConfig()
    assert c.frameworks_module is None
    assert c.startup_timeout == 600
    assert c.stage_dirs == ["/tmp"]
    assert c.ram_headroom_gb == 200.0
    assert c.stage_streams == 1


def test_parse_contract_example(tmp_path):
    c = load_config(_write(tmp_path, ERGO_YAML))
    assert c.frameworks_module == "frameworks/2026.1.0"
    assert c.startup_timeout == 2400
    (m,) = c.models
    assert (m.tensor_parallel_size, m.pipeline_parallel_size, m.tiles_per_instance) == (4, 3, 12)
    assert m.env == {"PYTHONPATH": "/home/ogokdemir/ergo/plugin", "VLLM_XPU_ENABLE_XPU_GRAPH": "1"}
    assert m.enforce_eager is False
    assert m.startup_timeout == 1800
    assert m.prewarm == ["harmony"]


def test_env_numbers_become_strings(tmp_path):
    c = load_config(_write(tmp_path, """\
        models:
          - model: m
            env: {VLLM_XPU_ENABLE_XPU_GRAPH: 1, RATIO: 0.5}
        """))
    assert c.models[0].env == {"VLLM_XPU_ENABLE_XPU_GRAPH": "1", "RATIO": "0.5"}


def test_env_boolean_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="quote booleans"):
        load_config(_write(tmp_path, """\
            models:
              - model: m
                env: {FLAG: true}
            """))


def test_null_dtype_and_empty_prewarm(tmp_path):
    c = load_config(_write(tmp_path, """\
        models:
          - model: m
            dtype: null
            prewarm: []
            numa: none
        """))
    m = c.models[0]
    assert m.dtype is None and m.prewarm == [] and m.numa == "none"


def test_single_model_top_level_accepts_new_fields(tmp_path):
    c = load_config(_write(tmp_path, """\
        model: ergo
        tensor_parallel_size: 4
        pipeline_parallel_size: 3
        enforce_eager: false
        env: {A: b}
        """))
    (m,) = c.models
    assert (m.tensor_parallel_size, m.pipeline_parallel_size) == (4, 3)
    assert m.enforce_eager is False and m.env == {"A": "b"}


def test_unknown_model_key_warns(tmp_path, capsys):
    load_config(_write(tmp_path, """\
        models:
          - model: m
            pipeline_parallel: 3
        """))
    assert "pipeline_parallel" in capsys.readouterr().err


@pytest.mark.parametrize("tp,pp", [(5, 3), (6, 3), (4, 5)])
def test_multi_node_instance_must_use_whole_nodes(tp, pp):
    c = AegisConfig(models=[ModelConfig(model="m", tensor_parallel_size=tp, pipeline_parallel_size=pp)])
    with pytest.raises(ValueError, match="multiple of 12"):
        validate_config(c)


@pytest.mark.parametrize("tp,pp", [(4, 3), (4, 6), (12, 2), (8, 3), (5, 1), (2, 3)])
def test_valid_layouts(tp, pp):
    validate_config(AegisConfig(models=[ModelConfig(model="m", tensor_parallel_size=tp, pipeline_parallel_size=pp)]))


@pytest.mark.parametrize("kwargs,match", [
    ({"numa": "per-tile"}, "numa"),
    ({"prewarm": ["tiktoken"]}, "prewarm"),
    ({"prewarm": "harmony"}, "prewarm"),
    ({"env": {"BAD-NAME": "x"}}, "shell variable"),
    ({"env": ["A=b"]}, "mapping"),
    ({"startup_timeout": 0}, "startup_timeout"),
    ({"pipeline_parallel_size": 0}, "pipeline_parallel_size"),
])
def test_invalid_model_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        validate_config(AegisConfig(models=[ModelConfig(model="m", **kwargs)]))


def test_frameworks_module_excludes_conda_env():
    with pytest.raises(ValueError, match="only one"):
        validate_config(AegisConfig(conda_env="/x.tar.gz", frameworks_module="frameworks/2026.1.0"))


def test_yaml_round_trip_of_every_new_field():
    c = AegisConfig(
        account="A",
        frameworks_module="frameworks/2026.1.0",
        startup_timeout=1800,
        registry_port=9000,
        stage_dirs=["/tmp", "/dev/shm"],
        ram_headroom_gb=300.0,
        stage_streams=4,
        models=[ModelConfig(
            model="ergo",
            tensor_parallel_size=4,
            pipeline_parallel_size=6,
            model_source="/lus/models/Ergo",
            stage_weights=False,
            env={"PYTHONPATH": "/x/plugin", "VLLM_XPU_ENABLE_XPU_GRAPH": "1"},
            enforce_eager=False,
            dtype=None,
            trust_remote_code=False,
            numa="none",
            prewarm=[],
            startup_timeout=2400,
            extra_vllm_args=["--compilation-config", '{"mode": 0}'],
        )],
    )
    text = config_to_yaml(c)
    back = AegisConfig(**{k: v for k, v in yaml.safe_load(text).items() if k != "models"},
                       models=[ModelConfig(**e) for e in yaml.safe_load(text)["models"]])
    assert back.models == c.models
    for name in ("frameworks_module", "startup_timeout", "registry_port", "stage_dirs", "ram_headroom_gb",
                 "stage_streams"):
        assert getattr(back, name) == getattr(c, name)


def test_round_trip_through_load_config(tmp_path):
    c = load_config(_write(tmp_path, ERGO_YAML))
    again = load_config(_write(tmp_path, config_to_yaml(c)))
    assert again.models == c.models
    assert again.startup_timeout == 2400


def test_defaults_are_not_written():
    text = config_to_yaml(AegisConfig(models=[ModelConfig(model="m")]))
    assert yaml.safe_load(text)["models"] == [{"model": "m"}]
    for name in ("startup_timeout", "registry_port", "stage_dirs", "ram_headroom_gb", "frameworks_module",
                 "stage_streams"):
        assert name not in text


def test_hf_token_is_never_serialized():
    text = config_to_yaml(AegisConfig(hf_token="hf_secret", models=[ModelConfig(model="m")]))
    assert "hf_secret" not in text and "hf_token" not in text


def test_cli_pipeline_parallel_and_frameworks_module():
    c = AegisConfig()
    args = SimpleNamespace(model="ergo", tensor_parallel_size=4, pipeline_parallel_size=3,
                           frameworks_module="frameworks/2026.1.0")
    merge_cli_args(c, args)
    _normalize_models(c)
    assert c.frameworks_module == "frameworks/2026.1.0"
    assert c.models[0].tiles_per_instance == 12


@pytest.mark.parametrize("dirs", [[], ["tmp"], "/tmp", ["/tmp", "/tmp/"]])
def test_invalid_stage_dirs(dirs):
    with pytest.raises(ValueError, match="stage_dirs"):
        validate_config(AegisConfig(stage_dirs=dirs))


def test_stage_dirs_are_normalized():
    c = AegisConfig(stage_dirs=["/tmp/", "/dev/shm"])
    validate_config(c)
    assert c.stage_dirs == ["/tmp", "/dev/shm"]


@pytest.mark.parametrize("streams", [0, -1, True, 2.0, "4", None])
def test_invalid_stage_streams(streams):
    with pytest.raises(ValueError, match="stage_streams must be a positive integer"):
        validate_config(AegisConfig(stage_streams=streams))


def test_stage_streams_is_a_global_setting(tmp_path):
    c = load_config(_write(tmp_path, """\
        stage_dirs: [/tmp, /dev/shm]
        stage_streams: 4
        models:
          - model: m
        """))
    assert c.stage_streams == 4
    assert load_config(_write(tmp_path, config_to_yaml(c))).stage_streams == 4  # reaches the job


@pytest.mark.parametrize("bad", [[True], [None], ["--x", ["y"]], "--max-model-len 4096"])
def test_extra_vllm_args_must_be_strings_or_numbers(bad):
    with pytest.raises(ValueError, match="extra_vllm_args"):
        validate_config(AegisConfig(models=[ModelConfig(model="m", extra_vllm_args=bad)]))


def test_top_level_model_keys_with_a_models_list_warn(tmp_path, capsys):
    c = load_config(_write(tmp_path, """\
        numa: none
        env: {A: b}
        models:
          - model: m
        """))
    assert c.models[0].numa == "socket0"
    err = capsys.readouterr().err
    assert "ignoring top-level model setting(s)" in err and "env, numa" in err


@pytest.mark.parametrize("module", ["frameworks/2026.1.0; touch /tmp/pwned", "frameworks $(id)",
                                    "frameworks`id`", "-frameworks", "a b"])
def test_frameworks_module_must_be_one_module_name(module):
    # Copilot review on PR #7: the value is rendered into `module load ...`
    # and the PBS bench line, so shell syntax in it would run in the job.
    with pytest.raises(ValueError, match="frameworks_module must be one module name"):
        validate_config(AegisConfig(frameworks_module=module))


@pytest.mark.parametrize("module", ["frameworks/2026.1.0", "oneapi/release/2026.1.0",
                                    "gcc-runtime/14.3.0-pzdp6un", "mpich/prd/5.0.0.aurora_test.87e2045"])
def test_real_module_names_are_accepted(module):
    validate_config(AegisConfig(frameworks_module=module))


def test_unstaged_download_into_the_node_local_cache_is_rejected():
    # Copilot review on PR #7: without model_source the download lands in
    # {hf_home}/hub on the launch node only; unstaged, other nodes never get it.
    m = ModelConfig(model="org/m", tensor_parallel_size=4, pipeline_parallel_size=6,
                    download_weights=True, stage_weights=False)
    with pytest.raises(ValueError, match="first node only"):
        validate_config(AegisConfig(models=[m]))


def test_unstaged_download_into_a_shared_model_source_is_fine():
    validate_config(AegisConfig(models=[ModelConfig(
        model="org/m", download_weights=True, stage_weights=False, model_source="/lus/shared/org-m")]))


@pytest.mark.parametrize("dtype", ["$(printf injected)", "bf16", "bfloat16 --x", "BFloat16"])
def test_dtype_must_be_one_of_vllms_choices(dtype):
    # Copilot review on PR #7: dtype reached the shell unquoted.
    with pytest.raises(ValueError, match="dtype must be one of"):
        validate_config(AegisConfig(models=[ModelConfig(model="m", dtype=dtype)]))


@pytest.mark.parametrize("dtype", ["auto", "half", "float16", "bfloat16", "float", "float32", None])
def test_vllm_dtypes_and_null_are_accepted(dtype):
    validate_config(AegisConfig(models=[ModelConfig(model="m", dtype=dtype)]))
