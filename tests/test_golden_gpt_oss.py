"""Regression tests: existing TP-only configs must render exactly as before.

The files in tests/golden/ were rendered by Aegis main (3ee0bd2) from
configs/single_model.yaml (gpt-oss-20b, TP=4, 2 instances, conda pack).
"""
import re

import pytest

from aegis.config import AegisConfig, ModelConfig, config_to_yaml, load_config
from aegis.scheduler import generate_pbs_script

from tests.helpers import GOLDEN_DIR, REPO_ROOT, fake_nodes, run_launch

RUN_DIR = "/home/user/local_runs/20260101_000000"

# Deliberate changes to main's output, as (old, new) text substitutions.
INTENDED = {
    "instance": [
        # ExaForge #14: no hard-coded /opt/aurora/<version> path (it dangled
        # once the 25.190.0 stack was removed); use the loaded oneAPI's.
        (
            'export OCL_ICD_SO="/opt/aurora/25.190.0/oneapi/2025.2/lib/libintelocl.so"\n'
            'export OCL_ICD_FILENAMES="/opt/aurora/25.190.0/oneapi/2025.2/lib/libintelocl.so"\n',
            "# CPU OpenCL runtime of the loaded oneAPI (no hard-coded stack version).\n"
            'if [ -n "${CMPLR_ROOT:-}" ]; then\n'
            '    export OCL_ICD_SO="${CMPLR_ROOT}/lib/libintelocl.so"\n'
            '    export OCL_ICD_FILENAMES="${CMPLR_ROOT}/lib/libintelocl.so"\n'
            "fi\n",
        ),
    ],
    "pbs": [
        # ExaForge #14: end the job when aegis launch fails instead of
        # sleeping until walltime.
        (
            "aegis launch --config /home/user/local_runs/20260101_000000/.aegis_config.yaml\n",
            "# Fail fast: if no instance comes up, end the job (freeing the nodes) instead\n"
            "# of sleeping until walltime. Scripts and logs stay in /home/user/local_runs/20260101_000000.\n"
            "aegis launch --config /home/user/local_runs/20260101_000000/.aegis_config.yaml || exit 1\n",
        ),
    ],
}


def _gpt_oss() -> AegisConfig:
    return load_config(REPO_ROOT / "configs" / "single_model.yaml")


def _golden(name: str, kind: str = "") -> str:
    """main's render with the INTENDED changes for this kind of file applied."""
    text = (GOLDEN_DIR / name).read_text()
    for old, new in INTENDED.get(kind, []):
        if old in text:
            text = text.replace(old, new)
    return text


def _mask(script: str):
    m = re.search(r'^export ZE_AFFINITY_MASK="([^"]*)"', script, re.M)
    return m.group(1) if m else None


def _port(script: str) -> int:
    return int(re.search(r"--port (\d+)", script).group(1))


def test_pbs_script_unchanged():
    assert generate_pbs_script(_gpt_oss(), run_dir=RUN_DIR) == _golden("gpt_oss_pbs_job.sh", "pbs")


def test_embedded_config_yaml_unchanged():
    assert config_to_yaml(_gpt_oss()) == _golden("gpt_oss_config.yaml")


def test_conda_instance_scripts_unchanged(tmp_path, monkeypatch):
    res = run_launch(_gpt_oss(), fake_nodes(1), tmp_path, monkeypatch)
    scripts = [l["script"] for l in res["launched"]]
    assert scripts == [_golden("gpt_oss_instance_0.sh", "instance"), _golden("gpt_oss_instance_1.sh", "instance")]


def test_frameworks_instance_script_unchanged(tmp_path, monkeypatch):
    cfg = _gpt_oss()
    cfg.conda_env = None
    res = run_launch(cfg, fake_nodes(1), tmp_path, monkeypatch)
    assert res["launched"][1]["script"] == _golden("gpt_oss_frameworks_instance_1.sh", "instance")


def test_single_node_mpiexec_command_shape(tmp_path, monkeypatch):
    nodes = fake_nodes(1)
    res = run_launch(_gpt_oss(), nodes, tmp_path, monkeypatch)
    for l in res["launched"]:
        cmd = l["cmd"]
        assert cmd[:5] == ["mpiexec", "-n", "1", "--host", nodes[0]]
        assert cmd[5] == "-o"


def test_three_tp4_instances_per_node(tmp_path, monkeypatch):
    cfg = _gpt_oss()
    cfg.models[0].instances = 6
    assert cfg.nodes_needed == 2
    nodes = fake_nodes(2)
    res = run_launch(cfg, nodes, tmp_path, monkeypatch)
    got = [(l["cmd"][4], _port(l["script"]), _mask(l["script"])) for l in res["launched"]]
    masks = ["0,1,2,3", "4,5,6,7", "8,9,10,11"]
    assert got == [(nodes[n], 8000 + s, masks[s]) for n in range(2) for s in range(3)]
    assert res["endpoints"] == [f"{nodes[n]}:{8000 + s}" for n in range(2) for s in range(3)]


def test_multi_model_node_offsets(tmp_path, monkeypatch):
    cfg = AegisConfig(conda_env="/x/env.tar.gz", models=[
        ModelConfig(model="big", instances=1, tensor_parallel_size=8),
        ModelConfig(model="small", instances=4, tensor_parallel_size=1),
    ])
    assert cfg.nodes_needed == 2
    nodes = fake_nodes(2)
    res = run_launch(cfg, nodes, tmp_path, monkeypatch)
    got = [(l["cmd"][4], _port(l["script"]), _mask(l["script"])) for l in res["launched"]]
    assert got == [(nodes[0], 8000, "0,1,2,3,4,5,6,7")] + [
        (nodes[1], 8000 + i, str(i)) for i in range(4)
    ]


@pytest.mark.parametrize("tp,instances,nodes", [(1, 12, 1), (1, 13, 2), (4, 3, 1), (4, 96, 32), (8, 2, 2), (12, 2, 2)])
def test_nodes_needed_tp_only(tp, instances, nodes):
    cfg = AegisConfig(models=[ModelConfig(model="m", instances=instances, tensor_parallel_size=tp)])
    assert cfg.nodes_needed == nodes
