"""Node math: tiles_per_instance = TP x PP drives packing, masks, ports and node counts."""
import pytest

from aegis.config import AegisConfig, ModelConfig
from aegis.launcher import plan_instances

from tests.helpers import fake_nodes

ALL_TILES = ",".join(str(t) for t in range(12))


def _cfg(*models: ModelConfig) -> AegisConfig:
    return AegisConfig(models=list(models))


def _layout(cfg: AegisConfig, nodes: list[str]):
    return [(i.nodes, i.port, i.ze_affinity_mask) for i in plan_instances(cfg, nodes)]


@pytest.mark.parametrize("tp,pp,tiles,per_node,nodes_per", [
    (4, 1, 4, 3, 1),
    (2, 2, 4, 3, 1),
    (4, 3, 12, 1, 1),
    (12, 1, 12, 1, 1),
    (4, 6, 24, 1, 2),
    (12, 3, 36, 1, 3),
    (5, 1, 5, 2, 1),
])
def test_model_geometry(tp, pp, tiles, per_node, nodes_per):
    m = ModelConfig(model="m", tensor_parallel_size=tp, pipeline_parallel_size=pp)
    assert (m.tiles_per_instance, m.instances_per_node, m.nodes_per_instance) == (tiles, per_node, nodes_per)


def test_pipeline_parallel_is_not_packed_three_per_node():
    # ExaForge #16: TP=4 x PP=3 is one 12-tile instance per node, not 3 TP=4 instances.
    cfg = _cfg(ModelConfig(model="ergo", instances=2, tensor_parallel_size=4, pipeline_parallel_size=3))
    nodes = fake_nodes(2)
    assert cfg.nodes_needed == 2
    assert _layout(cfg, nodes) == [([nodes[0]], 8000, ALL_TILES), ([nodes[1]], 8000, ALL_TILES)]


def test_tp2_pp2_packs_like_tp4():
    cfg = _cfg(ModelConfig(model="m", instances=3, tensor_parallel_size=2, pipeline_parallel_size=2))
    n = fake_nodes(1)
    assert _layout(cfg, n) == [(n, 8000, "0,1,2,3"), (n, 8001, "4,5,6,7"), (n, 8002, "8,9,10,11")]


def test_two_node_instances_get_consecutive_node_groups():
    cfg = _cfg(ModelConfig(model="ergo", instances=2, tensor_parallel_size=4, pipeline_parallel_size=6))
    nodes = fake_nodes(4)
    assert cfg.nodes_needed == 4
    assert _layout(cfg, nodes) == [(nodes[0:2], 8000, None), (nodes[2:4], 8000, None)]


def test_mixed_models_start_on_fresh_nodes():
    cfg = _cfg(
        ModelConfig(model="gpt-oss", instances=4, tensor_parallel_size=4),          # 2 nodes
        ModelConfig(model="ergo", tensor_parallel_size=4, pipeline_parallel_size=3),  # 1 node
        ModelConfig(model="ergo-2n", tensor_parallel_size=4, pipeline_parallel_size=6),  # 2 nodes
    )
    nodes = fake_nodes(5)
    assert cfg.nodes_needed == 5
    plan = plan_instances(cfg, nodes)
    assert [(i.model.model, i.nodes) for i in plan] == [
        ("gpt-oss", [nodes[0]]), ("gpt-oss", [nodes[0]]), ("gpt-oss", [nodes[0]]),
        ("gpt-oss", [nodes[1]]),
        ("ergo", [nodes[2]]),
        ("ergo-2n", nodes[3:5]),
    ]


def test_tp8_counts_one_instance_per_node():
    # Today's ceil(instances*TP/12) asked for 2 nodes here and the launch then
    # failed with IndexError; TP=8 leaves 4 tiles idle, so 3 instances need 3 nodes.
    cfg = _cfg(ModelConfig(model="m", instances=3, tensor_parallel_size=8))
    assert cfg.nodes_needed == 3
    assert [i.nodes for i in plan_instances(cfg, fake_nodes(3))] == [[n] for n in fake_nodes(3)]
