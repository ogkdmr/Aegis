"""Values inherited from main that are rendered into job and instance scripts."""
import shutil
import subprocess

import pytest

from aegis.config import AegisConfig, ModelConfig, validate_config
from aegis.scheduler import generate_pbs_script

from tests.helpers import fake_nodes, run_launch, run_with_stubs

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.mark.parametrize("field,value", [
    ("account", "ModCon\nrm -rf ~"), ("queue", "debug; id"), ("walltime", "01:00:00\necho hi"),
    ("filesystems", "flare:home $(id)"), ("walltime", "one hour"),
])
def test_pbs_directive_values_are_validated(field, value):
    # A newline in a #PBS directive value ends the directive and runs the rest
    # as shell code in the job; qsub parses these lines, so quoting is no help.
    with pytest.raises(ValueError, match=field):
        validate_config(AegisConfig(**{field: value}))


@pytest.mark.parametrize("field,value", [
    ("account", "ModCon"), ("queue", "debug-scaling"), ("walltime", "01:00:00"), ("walltime", "3600"),
    ("filesystems", "flare:home"), ("filesystems", "home:flare:eagle"),
])
def test_usual_pbs_values_pass(field, value):
    validate_config(AegisConfig(**{field: value}))


def test_pbs_script_quotes_paths_and_the_bench_model():
    cfg = AegisConfig(account="A", bench=True, aegis_env="/home/u s/envs/aegis",
                      endpoints_file="/home/u s/local_runs/x/aegis_endpoints.txt",
                      models=[ModelConfig(model="org/m $(id)")])
    script = generate_pbs_script(cfg, run_dir="/home/u s/local_runs/x")
    for quoted in ("mkdir -p '/home/u s/local_runs/x'\n", "conda activate '/home/u s/envs/aegis'\n",
                   "aegis launch --config '/home/u s/local_runs/x'/.aegis_config.yaml || exit 1\n",
                   "    --model 'org/m $(id)'\n", "    --endpoints-file '/home/u s/local_runs/x/aegis_endpoints.txt'\n"):
        assert quoted in script
    check = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert check.returncode == 0, check.stderr


def test_conda_archive_path_is_quoted(tmp_path, monkeypatch):
    cfg = AegisConfig(conda_env="/packs/env$(printf INJECTED).tar.gz", models=[ModelConfig(model="m", tensor_parallel_size=4)])
    (inst,) = run_launch(cfg, fake_nodes(1), tmp_path, monkeypatch)["launched"]
    assert "    tar -xzf '/tmp/env$(printf INJECTED).tar.gz' -C /tmp/conda_env\n" in inst["script"]


@needs_bash
def test_hf_home_reaches_the_instance_verbatim(tmp_path, monkeypatch):
    hf_home = '/tmp/hf $x "home"'
    cfg = AegisConfig(hf_home=hf_home, models=[ModelConfig(model="m", tensor_parallel_size=4)])
    (inst,) = run_launch(cfg, fake_nodes(1), tmp_path / "launch", monkeypatch)["launched"]
    assert run_with_stubs(inst["script"], tmp_path)["env"]["HF_HOME"] == hf_home


@pytest.mark.parametrize("field,value", [
    ("port_start", "8000; id"), ("port_start", 70000), ("registry_port", "8471 x"),
    ("bench_num_prompts", "100; id"), ("bench_num_prompts", 0), ("port_start", True),
])
def test_numbers_rendered_into_scripts_are_validated(field, value):
    # --port, --num-prompts (inside the PBS bench array) and the registry port
    # are rendered as bare words; a YAML string there would be shell syntax.
    with pytest.raises(ValueError, match=field):
        validate_config(AegisConfig(**{field: value}))
