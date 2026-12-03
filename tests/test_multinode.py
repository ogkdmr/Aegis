"""Multi-node instances: one vLLM instance over k nodes (ExaForge #16)."""
import shutil

import pytest

from aegis.config import AegisConfig, ModelConfig
from aegis.launcher import _master_port

from tests.helpers import fake_nodes, run_launch, run_with_stubs

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _two_node(instances=1, **kw) -> AegisConfig:
    model = ModelConfig(model="ergo", instances=instances, tensor_parallel_size=4,
                        pipeline_parallel_size=6, **kw)
    return AegisConfig(frameworks_module="frameworks/2026.1.0", models=[model])


def _short(node: str) -> str:
    return node.split(".")[0]


def test_one_mpiexec_per_instance_over_its_nodes(tmp_path, monkeypatch):
    nodes = fake_nodes(4)
    res = run_launch(_two_node(instances=2), nodes, tmp_path, monkeypatch)
    cmds = [l["cmd"] for l in res["launched"]]
    assert [c[:7] for c in cmds] == [
        ["mpiexec", "-n", "2", "--ppn", "1", "--hosts", f"{nodes[0]},{nodes[1]}"],
        ["mpiexec", "-n", "2", "--ppn", "1", "--hosts", f"{nodes[2]},{nodes[3]}"],
    ]


def test_only_node0_is_an_endpoint(tmp_path, monkeypatch):
    nodes = fake_nodes(4)
    res = run_launch(_two_node(instances=2), nodes, tmp_path, monkeypatch)
    assert res["endpoints"] == [f"{nodes[0]}:8000", f"{nodes[2]}:8000"]
    registered = [a for a in res["heartbeat"] if a.startswith("vllm-")]
    assert registered == [f"vllm-{nodes[0]}-8000:{nodes[0]}:8000:ergo", f"vllm-{nodes[2]}-8000:{nodes[2]}:8000:ergo"]


def test_script_maps_hostnames_to_node_ranks(tmp_path, monkeypatch):
    nodes = fake_nodes(2)
    script = run_launch(_two_node(), nodes, tmp_path, monkeypatch)["launched"][0]["script"]
    assert f"    {_short(nodes[0])}) NODE_RANK=0 ;;\n    {_short(nodes[1])}) NODE_RANK=1 ;;\n" in script
    assert f"getent hosts {_short(nodes[0])}.hsn.cm.aurora.alcf.anl.gov" in script
    for flag in ("--nnodes 2 \\", '--node-rank "$NODE_RANK" \\', '--master-addr "$MASTER_ADDR" \\',
                 "--master-port 8012 $HEADLESS \\", "--pipeline-parallel-size 6 \\"):
        assert flag in script
    assert "ZE_AFFINITY_MASK" not in script
    assert script.rstrip().endswith("exit 1")


@needs_bash
@pytest.mark.parametrize("rank", [0, 1])
def test_vllm_argv_on_each_node(tmp_path, monkeypatch, rank):
    nodes = fake_nodes(2)
    script = run_launch(_two_node(), nodes, tmp_path / "launch", monkeypatch)["launched"][0]["script"]
    run = run_with_stubs(script, tmp_path, hostname=_short(nodes[rank]))
    assert run["returncode"] == 1  # vLLM returned: tell mpiexec to stop the other node
    argv = run["argv"]
    assert argv[argv.index("--nnodes") + 1] == "2"
    assert argv[argv.index("--node-rank") + 1] == str(rank)
    assert argv[argv.index("--master-addr") + 1] == "10.0.0.0"  # node 0's HSN address
    assert argv[argv.index("--master-port") + 1] == "8012"
    assert ("--headless" in argv) is (rank > 0)
    assert run["env"]["VLLM_HOST_IP"] == f"10.0.0.{rank}"


@needs_bash
def test_unknown_host_aborts_before_vllm(tmp_path, monkeypatch):
    script = run_launch(_two_node(), fake_nodes(2), tmp_path / "launch", monkeypatch)["launched"][0]["script"]
    run = run_with_stubs(script, tmp_path, hostname="x9999c9s9b9n9")
    assert run["returncode"] == 1 and run["argv"] is None
    assert "is not a node of this instance" in run["stderr"]


def test_numa_none_unbinds_all_nodes(tmp_path, monkeypatch):
    res = run_launch(_two_node(numa="none"), fake_nodes(2), tmp_path, monkeypatch)
    cmd = res["launched"][0]["cmd"]
    assert cmd[:5] == ["mpiexec", "--cpu-bind", "none", "-n", "2"]
    assert "numactl" not in res["launched"][0]["script"]


def test_single_node_instances_are_unchanged(tmp_path, monkeypatch):
    cfg = AegisConfig(models=[ModelConfig(model="ergo", tensor_parallel_size=4, pipeline_parallel_size=3)])
    (inst,) = run_launch(cfg, fake_nodes(1), tmp_path, monkeypatch)["launched"]
    for absent in ("--nnodes", "NODE_RANK", "--headless"):
        assert absent not in inst["script"]
    assert inst["script"].rstrip().endswith("exit 0")


def test_master_port_avoids_api_and_registry_ports():
    assert _master_port(AegisConfig()) == 8012
    assert _master_port(AegisConfig(port_start=8459)) == 8472  # 8471 is the registry
