"""Weight staging: checkpoint detection, layout over stage dirs, capacity checks (ExaForge #18)."""
import itertools
import json
import os
import re
import shlex
import stat
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aegis import launcher, staging
from aegis.config import AegisConfig, ModelConfig
from aegis.staging import (
    GB,
    StagingError,
    check_capacity,
    checkpoint_format,
    hub_cache,
    plan_staging,
    served_path,
)

from tests.helpers import fake_nodes, run_launch

GiB = 2**30
Usage = namedtuple("Usage", "total used free")
TMPFS_FREE = 527624644 * 1024          # Aurora compute node: /tmp and /dev/shm, 504G each
MEM_AVAILABLE_KB = 1118 * 2**20         # `free -g`: 1118 GiB available at job start


def make_ergo(root: Path) -> Path:
    """A sparse stand-in for the 626 GB, 65-shard Ergo checkpoint."""
    ckpt = root / "models" / "Ergo"
    (ckpt / "assets").mkdir(parents=True)
    (ckpt / "config.json").write_text('{"model_type": "ergo"}')
    (ckpt / "model.safetensors.index.json").write_text("{}")
    (ckpt / "tokenizer.model").write_bytes(b"x" * 1000)
    (ckpt / "assets" / "logo.png").write_bytes(b"x" * 10)
    sizes = [12885983240, 1376977928] + [9711093768] * 63
    for i, size in enumerate(sizes, 1):
        with open(ckpt / f"model-{i:05d}-of-00065.safetensors", "wb") as f:
            f.truncate(size)
    return ckpt


def make_hf_cache(root: Path, name="models--openai--gpt-oss-20b") -> Path:
    tree = root / "hub" / name
    (tree / "blobs").mkdir(parents=True)
    (tree / "snapshots" / "abc").mkdir(parents=True)
    with open(tree / "blobs" / "b1", "wb") as f:
        f.truncate(13 * GB)
    (tree / "snapshots" / "abc" / "model.safetensors").symlink_to("../../blobs/b1")
    return tree


@pytest.fixture
def node(tmp_path, monkeypatch):
    """Two RAM-backed stage dirs with Aurora's limits, and Aurora's MemAvailable."""
    tmp, shm = tmp_path / "node_tmp", tmp_path / "node_shm"
    tmp.mkdir()
    shm.mkdir()
    mounts = {"/": "xfs", os.path.realpath(tmp): "tmpfs", os.path.realpath(shm): "tmpfs"}
    used: dict[str, int] = {}
    monkeypatch.setattr(staging.shutil, "disk_usage",
                        lambda p: Usage(TMPFS_FREE, used.get(str(p), 0), TMPFS_FREE - used.get(str(p), 0)))
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 1189000000 kB\nMemAvailable: {MEM_AVAILABLE_KB} kB\n")
    return {"tmp": str(tmp), "shm": str(shm), "mounts": mounts, "meminfo": str(meminfo), "used": used}


def _ergo_config(ckpt: Path, stage_dirs, **kw) -> AegisConfig:
    return AegisConfig(stage_dirs=list(stage_dirs), models=[ModelConfig(
        model="ergo", tensor_parallel_size=4, pipeline_parallel_size=3, model_source=str(ckpt), **kw)])


# -- checkpoint format -----------------------------------------------------

def test_checkpoint_formats(tmp_path):
    assert checkpoint_format(make_ergo(tmp_path)) == "plain"
    assert checkpoint_format(make_hf_cache(tmp_path)) == "hf_cache"
    assert checkpoint_format(tmp_path / "missing" / "models--a--b") == "hf_cache"
    assert checkpoint_format(tmp_path / "missing" / "Ergo") == "plain"


def test_snapshot_dir_is_rejected(tmp_path):
    with pytest.raises(StagingError, match="models--<org>--<name>"):
        checkpoint_format(make_hf_cache(tmp_path) / "snapshots" / "abc")


def test_other_sources_are_staged_as_before(tmp_path, node):
    # e.g. a Mistral-format dir (params.json) or a GGUF file: main staged
    # these into {hf_home}/hub and served them by the model name.
    mistral = tmp_path / "Mistral-Large"
    mistral.mkdir()
    (mistral / "params.json").write_text("{}")
    assert checkpoint_format(mistral) == "other"
    m = ModelConfig(model=f"{node['tmp']}/hf_home/hub/Mistral-Large", model_source=str(mistral))
    assert served_path(m, ["/tmp"]) is None and hub_cache(m) is None
    cfg = AegisConfig(hf_home=f"{node['tmp']}/hf_home", models=[m])
    (copy,) = plan_staging(cfg, node["mounts"]).copies
    assert (copy.target, copy.entries) == (f"{node['tmp']}/hf_home/hub/Mistral-Large", None)


def test_served_path_and_hub_cache(tmp_path):
    ergo, hf = str(make_ergo(tmp_path)), str(make_hf_cache(tmp_path))
    dirs = ["/tmp", "/dev/shm"]
    assert served_path(ModelConfig(model="ergo", model_source=ergo), dirs) == "/tmp/Ergo"
    assert served_path(ModelConfig(model="ergo", model_source=ergo, stage_weights=False), dirs) == ergo
    assert served_path(ModelConfig(model="gpt", model_source=hf), dirs) is None
    assert served_path(ModelConfig(model="gpt"), dirs) is None
    assert hub_cache(ModelConfig(model="gpt", model_source=hf)) is None
    assert hub_cache(ModelConfig(model="gpt", model_source=hf, stage_weights=False)) == str(Path(hf).parent)


# -- plan -----------------------------------------------------------------

def test_single_stage_dir_copies_the_whole_tree(tmp_path, node):
    ckpt = make_ergo(tmp_path)
    plan = plan_staging(_ergo_config(ckpt, [node["tmp"]]), node["mounts"])
    (copy,) = plan.copies
    assert (copy.source, copy.target, copy.entries) == (ckpt, f"{node['tmp']}/Ergo", None)
    assert copy.nbytes == staging.tree_bytes(ckpt) > 626 * GB
    assert plan.links == {}


def test_shards_are_spread_over_stage_dirs_and_linked(tmp_path, node):
    ckpt = make_ergo(tmp_path)
    plan = plan_staging(_ergo_config(ckpt, [node["tmp"], node["shm"]]), node["mounts"])
    primary, secondary = plan.copies
    assert primary.target == f"{node['tmp']}/Ergo" and secondary.target == f"{node['shm']}/Ergo"
    for small in ("config.json", "model.safetensors.index.json", "tokenizer.model", "assets"):
        assert small in primary.entries
    shards = sorted(p.name for p in ckpt.glob("*.safetensors"))
    assert sorted(e for e in primary.entries + secondary.entries if e.endswith(".safetensors")) == shards
    # Balanced to within one shard, and each half fits a 504G tmpfs.
    assert abs(primary.nbytes - secondary.nbytes) < 13 * GB
    assert max(primary.nbytes, secondary.nbytes) < TMPFS_FREE
    assert plan.links == {
        f"{node['tmp']}/Ergo": {n: f"{node['shm']}/Ergo/{n}" for n in sorted(secondary.entries)}
    }


def test_hf_cache_keeps_todays_target(tmp_path, node):
    tree = make_hf_cache(tmp_path)
    cfg = AegisConfig(hf_home=f"{node['tmp']}/hf_home", stage_dirs=[node["tmp"], node["shm"]],
                      models=[ModelConfig(model="openai/gpt-oss-20b", model_source=str(tree), download_weights=True)])
    (copy,) = plan_staging(cfg, node["mounts"]).copies
    assert copy.target == f"{node['tmp']}/hf_home/hub/models--openai--gpt-oss-20b"
    assert copy.entries is None
    assert copy.no_root_write is False  # the first node does not hold the weights yet
    assert copy.nbytes == 13 * GB       # blobs once; snapshot symlinks are free


def test_same_source_twice_is_staged_once(tmp_path, node):
    ckpt = str(make_ergo(tmp_path))
    cfg = AegisConfig(stage_dirs=[node["tmp"]], models=[
        ModelConfig(model="ergo", model_source=ckpt), ModelConfig(model="ergo-eager", model_source=ckpt)])
    assert len(plan_staging(cfg, node["mounts"]).copies) == 1


def test_two_sources_with_one_basename_collide(tmp_path, node):
    a, b = make_ergo(tmp_path / "a"), make_ergo(tmp_path / "b")
    cfg = AegisConfig(stage_dirs=[node["tmp"]], models=[
        ModelConfig(model="x", model_source=str(a)), ModelConfig(model="y", model_source=str(b))])
    with pytest.raises(StagingError, match="both be staged"):
        plan_staging(cfg, node["mounts"])


def test_unstaged_models_are_skipped(tmp_path, node):
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"]], stage_weights=False)
    assert plan_staging(cfg, node["mounts"]).copies == []


# -- capacity ---------------------------------------------------------------

def test_ergo_does_not_fit_one_tmpfs(tmp_path, node):
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"]])
    plan = plan_staging(cfg, node["mounts"])
    with pytest.raises(StagingError) as err:
        check_capacity(plan, cfg, node["mounts"], node["meminfo"])
    msg = str(err.value)
    assert re.search(r"node_tmp \(tmpfs\) needs 626\.\d GB but has 540\.3 GB free", msg)
    assert "stage_dirs: [/tmp, /dev/shm]" in msg and "stage_weights: false" in msg


def test_ergo_fits_tmp_plus_shm(tmp_path, node):
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    summary = check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], node["meminfo"])
    assert len(summary) == 3
    assert summary[-1].startswith("RAM: 626.")


def test_ram_headroom_is_enforced(tmp_path, node):
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    cfg.ram_headroom_gb = 600
    with pytest.raises(StagingError, match=r"below ram_headroom_gb \(600 GB\)"):
        check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], node["meminfo"])


def test_disk_backed_dirs_skip_the_ram_check(tmp_path, node):
    node["mounts"][os.path.realpath(node["tmp"])] = "xfs"
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    plan = plan_staging(cfg, node["mounts"])
    summary = check_capacity(plan, cfg, node["mounts"], node["meminfo"])
    shm_bytes = plan.usage[os.path.realpath(node["shm"])]
    assert summary[-1].startswith(f"RAM: {shm_bytes / GB:.1f} GB staged")  # only the tmpfs half


def test_ram_failure_hints(tmp_path, node):
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    cfg.ram_headroom_gb = 10_000
    with pytest.raises(StagingError) as err:
        check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], node["meminfo"])
    assert "To fix: lower ram_headroom_gb if the node can spare the memory; or set stage_weights: false" in str(err.value)


def _conda_pack(tmp_path, unpacked: int) -> Path:
    """A small .tar.gz that expands to `unpacked` bytes."""
    import tarfile
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"\0" * unpacked)
    tarball = tmp_path / "env.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(payload, arcname="lib/payload.bin")
    return tarball


def test_conda_env_counts_against_tmp(tmp_path, node, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tarball = _conda_pack(tmp_path, 3_000_000)
    node["mounts"]["/tmp"] = "tmpfs"
    cfg = AegisConfig(conda_env=str(tarball), stage_dirs=[node["tmp"]], models=[ModelConfig(model="m")])
    assert plan_staging(cfg, node["mounts"]).usage["/tmp"] == tarball.stat().st_size + 3_000_000


def test_meminfo_parsing(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal: 10 kB\nMemFree: 5 kB\nMemAvailable: 7 kB\n")
    assert staging.mem_available(str(f)) == 7 * 1024


def test_mount_lookup_uses_the_longest_prefix(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    real = os.path.realpath(tmp_path)
    mounts = {"/": "xfs", real: "tmpfs", f"{real}/a": "ext4"}
    assert staging.mount_of(tmp_path / "a" / "b" / "not_yet", mounts) == f"{real}/a"
    assert staging.mount_of(tmp_path, mounts) == real


# -- broadcasts ---------------------------------------------------------------

BCAST = ["mpiexec", "-ppn", "1", "--cpu-bind", "numa", "/x/bcast"]


FINALIZE = ["mpiexec", "-ppn", "1", sys.executable, "-I", "-c"]  # then the program, then the dirs as JSON


def _stage(cfg: AegisConfig, plan, tmp_path, finalize: list | None = None) -> list[list[str]]:
    """The bcast commands stage_weights runs (args after BCAST). The finalize
    pass, if any, must come last; its dirs go into *finalize*."""
    cfg.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
    calls = []
    run = lambda cmd, env: calls.append(cmd) or MagicMock(returncode=0)  # noqa: E731
    with patch.object(launcher, "_ensure_bcast", return_value=Path("/x/bcast")), \
         patch.object(launcher.subprocess, "run", side_effect=run):
        launcher.stage_weights(cfg, plan)
    if calls and calls[-1][:6] == FINALIZE:
        assert calls[-1][6] == launcher._FINALIZE
        if finalize is not None:
            finalize.extend(json.loads(calls[-1][7]))
        calls = calls[:-1]
    assert all(c[:6] == BCAST for c in calls)
    return [c[6:] for c in calls]


def test_whole_tree_broadcast_is_todays_command(tmp_path, node):
    ckpt = make_ergo(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"]])
    assert _stage(cfg, plan_staging(cfg, node["mounts"]), tmp_path) == [[str(ckpt), node["tmp"]]]


def test_split_broadcasts_then_links(tmp_path, node):
    ckpt = make_ergo(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    plan = plan_staging(cfg, node["mounts"])
    primary, secondary, links = _stage(cfg, plan, tmp_path)
    assert primary[:2] == ["--private", "--files-from"] and primary[3:] == [str(ckpt), f"{node['tmp']}/Ergo"]
    assert Path(primary[2]).read_bytes().decode().split("\0")[:-1] == plan.copies[0].entries
    assert secondary[:2] == ["--private", "--files-from"] and secondary[3:] == [str(ckpt), f"{node['shm']}/Ergo"]
    assert Path(secondary[2]).read_bytes().decode().split("\0")[:-1] == plan.copies[1].entries
    tree, dest = links
    assert dest == node["tmp"] and Path(tree).name == "Ergo"
    assert {p.name: os.readlink(p) for p in Path(tree).iterdir()} == plan.links[f"{node['tmp']}/Ergo"]


def test_gpt_oss_hf_cache_broadcast_has_no_root_write_flag(tmp_path, node):
    # main passed --no-root-write whenever download_weights was set, so the
    # first node never received weights that were not downloaded there.
    tree = make_hf_cache(tmp_path)
    cfg = AegisConfig(hf_home=f"{node['tmp']}/hf_home", models=[
        ModelConfig(model="openai/gpt-oss-20b", model_source=str(tree), download_weights=True)])
    assert _stage(cfg, plan_staging(cfg, node["mounts"]), tmp_path) == [[str(tree), f"{node['tmp']}/hf_home/hub"]]


def test_download_into_hf_home_skips_the_root_write(tmp_path, node):
    hf_home = f"{node['tmp']}/hf_home"
    cfg = AegisConfig(hf_home=hf_home, models=[ModelConfig(model="org/m", download_weights=True)])

    def fake_download(repo, cache_dir, token):
        snapshot = Path(cache_dir) / "models--org--m" / "snapshots" / "abc"
        snapshot.mkdir(parents=True)
        return str(snapshot)

    with patch("huggingface_hub.snapshot_download", side_effect=fake_download):
        launcher.download_missing_weights(cfg)
    assert cfg.models[0].model_source == f"{hf_home}/hub/models--org--m"
    (copy,) = plan_staging(cfg, node["mounts"]).copies
    assert copy.no_root_write and copy.target == cfg.models[0].model_source


# -- serving ----------------------------------------------------------------

def test_staged_plain_checkpoint_is_served_by_path(tmp_path, monkeypatch):
    cfg = _ergo_config(make_ergo(tmp_path / "lus"), ["/tmp", "/dev/shm"])
    (inst,) = run_launch(cfg, fake_nodes(1), tmp_path, monkeypatch)["launched"]
    assert "vllm serve /tmp/Ergo \\\n    --served-model-name ergo \\" in inst["script"]


def test_unstaged_plain_checkpoint_is_served_in_place(tmp_path, monkeypatch):
    ckpt = make_ergo(tmp_path / "lus")
    cfg = _ergo_config(ckpt, ["/tmp"], stage_weights=False)
    (inst,) = run_launch(cfg, fake_nodes(1), tmp_path, monkeypatch)["launched"]
    assert f"vllm serve {ckpt} \\\n    --served-model-name ergo \\" in inst["script"]


def test_unstaged_hf_cache_is_served_by_name_from_its_cache(tmp_path, monkeypatch):
    tree = make_hf_cache(tmp_path / "flare")
    cfg = AegisConfig(models=[ModelConfig(model="openai/gpt-oss-20b", model_source=str(tree), stage_weights=False)])
    (inst,) = run_launch(cfg, fake_nodes(1), tmp_path, monkeypatch)["launched"]
    assert f"export HF_HUB_CACHE={shlex.quote(str(tree.parent))}\n" in inst["script"]
    assert "vllm serve openai/gpt-oss-20b \\" in inst["script"]
    assert "--served-model-name" not in inst["script"]


def test_missing_conda_env_is_a_clear_error(tmp_path, node):
    cfg = AegisConfig(conda_env=str(tmp_path / "gone.tar.gz"), models=[ModelConfig(model="m")])
    with pytest.raises(StagingError, match="conda_env .* does not exist"):
        plan_staging(cfg, node["mounts"])


# -- review fixes ---------------------------------------------------------------

def test_download_already_on_this_node_is_not_counted_twice(tmp_path, node):
    # The first node already holds the download: its free space and
    # MemAvailable already reflect it, so counting it again would fail a
    # 350 GB model on a 600 GB tmpfs with 250 GB left.
    hf_home = Path(node["tmp"]) / "hf_home"
    tree = make_hf_cache(hf_home, name="models--org--big")
    os.truncate(tree / "blobs" / "b1", 350 * GB)
    cfg = AegisConfig(hf_home=str(hf_home), models=[ModelConfig(model="org/big", model_source=str(tree))])
    node["used"][os.path.realpath(node["tmp"])] = TMPFS_FREE - 250 * GB
    plan = plan_staging(cfg, node["mounts"])
    (copy,) = plan.copies
    assert copy.no_root_write and copy.nbytes == 350 * GB
    check_capacity(plan, cfg, node["mounts"], node["meminfo"])  # does not raise


def test_plain_download_into_the_primary_dir_skips_the_root_write(tmp_path, node):
    ckpt = make_ergo(Path(node["tmp"]))  # node_tmp/models/Ergo
    cfg = AegisConfig(stage_dirs=[str(ckpt.parent)], models=[ModelConfig(model="ergo", model_source=str(ckpt))])
    (copy,) = plan_staging(cfg, node["mounts"]).copies
    assert copy.no_root_write and copy.target == str(ckpt)


def test_symlinked_source_is_copied_through_the_link(tmp_path, node):
    real = make_ergo(tmp_path / "v2")
    link = tmp_path / "models" / "Ergo"
    link.parent.mkdir()
    link.symlink_to(real)
    cfg = _ergo_config(link, [node["tmp"]])
    (copy,) = plan_staging(cfg, node["mounts"]).copies
    assert copy.target == f"{node['tmp']}/Ergo"  # named after the link, as served_path is
    assert copy.entries == sorted(os.listdir(real))  # bcast --files-from: tar -C follows the link
    assert copy.nbytes == staging.tree_bytes(real) > 626 * GB
    (args,) = _stage(cfg, plan_staging(cfg, node["mounts"]), tmp_path)
    assert args[:2] == ["--private", "--files-from"] and args[3:] == [str(link), f"{node['tmp']}/Ergo"]


def test_apptainer_sandbox_dir_is_accepted(tmp_path, node):
    sandbox = tmp_path / "vllm.sandbox"
    (sandbox / "bin").mkdir(parents=True)
    (sandbox / "bin" / "vllm").write_bytes(b"x" * 100)
    node["mounts"]["/tmp"] = "tmpfs"
    cfg = AegisConfig(apptainer_image=str(sandbox), models=[ModelConfig(model="m")])
    assert plan_staging(cfg, node["mounts"]).usage["/tmp"] == 100


def test_relative_model_source_is_staged_under_its_name(tmp_path, node, monkeypatch):
    # Copilot review on PR #7: `model_source: .` has an empty basename, so the
    # target was "/tmp/" and the whole-tree broadcast extracted into "/".
    ckpt = make_ergo(tmp_path)
    monkeypatch.chdir(ckpt)
    cfg = _ergo_config(".", [node["tmp"]])
    assert served_path(cfg.models[0], cfg.stage_dirs) == f"{node['tmp']}/Ergo"
    plan = plan_staging(cfg, node["mounts"])
    assert plan.copies[0].target == f"{node['tmp']}/Ergo"
    assert _stage(cfg, plan, tmp_path) == [[str(ckpt), node["tmp"]]]


def test_model_source_without_a_name_is_refused(node, monkeypatch):
    # Before the fix this sized (and would have broadcast) the whole root
    # filesystem; fail fast here instead of walking it.
    monkeypatch.setattr(staging, "tree_bytes", lambda p: pytest.fail(f"sized {p}"))
    cfg = AegisConfig(stage_dirs=[node["tmp"]], models=[ModelConfig(model="m", model_source="/")])
    with pytest.raises(StagingError, match="no directory name"):
        plan_staging(cfg, node["mounts"])


def test_resident_weights_still_get_the_ram_headroom_check(tmp_path, node):
    # Copilot review on PR #7: weights already at their target count 0 bytes,
    # which skipped the RAM check: a node with 100 GB MemAvailable passed
    # despite ram_headroom_gb: 200.
    hf_home = Path(node["tmp"]) / "hf_home"
    tree = make_hf_cache(hf_home, name="models--org--big")
    cfg = AegisConfig(hf_home=str(hf_home), models=[ModelConfig(model="org/big", model_source=str(tree))])
    low = tmp_path / "meminfo_low"
    low.write_text(f"MemAvailable: {100 * GB // 1024} kB\n")
    plan = plan_staging(cfg, node["mounts"])
    assert plan.copies[0].no_root_write
    with pytest.raises(StagingError, match=r"leave 100\.0 GB .* below ram_headroom_gb \(200 GB\)"):
        check_capacity(plan, cfg, node["mounts"], str(low))


def test_nothing_staged_skips_the_ram_check(tmp_path, node):
    low = tmp_path / "meminfo_low"
    low.write_text(f"MemAvailable: {10 * GB // 1024} kB\n")
    cfg = AegisConfig(stage_dirs=[node["tmp"]], models=[ModelConfig(model="org/m")])
    assert check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], str(low)) == []


def test_split_staging_never_copies_a_source_onto_itself(tmp_path, node):
    # Copilot review on PR #7 (P1): with model_source: /dev/shm/Ergo and
    # stage_dirs [/tmp, /dev/shm], the /dev/shm copy targeted its own source
    # without --no-root-write, and its bytes were counted again.
    import shutil as sh
    source = Path(node["shm"]) / "Ergo"
    sh.move(str(make_ergo(tmp_path / "build")), str(source))
    cfg = _ergo_config(source, [node["tmp"], node["shm"]])
    plan = plan_staging(cfg, node["mounts"])
    by_target = {c.target: c for c in plan.copies}
    assert by_target[str(source)].no_root_write
    assert not by_target[f"{node['tmp']}/Ergo"].no_root_write
    assert plan.usage[os.path.realpath(node["shm"])] == 0  # already resident on this node



def test_conda_capacity_includes_the_unpacked_env(tmp_path, node, monkeypatch):
    # Copilot review on PR #7: only the archive was reserved, but /tmp holds
    # the archive and the env unpacked next to it; a 10 MB env passed with 5 MB free.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tarball = _conda_pack(tmp_path, 10_000_000)
    node["mounts"]["/tmp"] = "xfs"
    node["used"]["/tmp"] = TMPFS_FREE - 5_000_000
    cfg = AegisConfig(conda_env=str(tarball), models=[ModelConfig(model="m")])
    with pytest.raises(StagingError, match=r"/tmp \(xfs\) needs 0\.0 GB but has 0\.0 GB free"):
        check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], node["meminfo"])


def test_unpacked_size_is_measured_once_per_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tarball = _conda_pack(tmp_path, 1_000_000)
    assert staging.unpacked_bytes(str(tarball)) == 1_000_000
    with patch("tarfile.open", side_effect=AssertionError("measured twice")):
        assert staging.unpacked_bytes(str(tarball)) == 1_000_000


def test_file_lists_are_nul_separated(tmp_path, node):
    # Copilot review on PR #7 (P1): newline-separated --files-from lists let
    # an entry named "evil\n.." add ".." (the checkpoint's parent) to the copy.
    ckpt = make_ergo(tmp_path)
    (ckpt / "evil\n..").write_text("x")
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    plan = plan_staging(cfg, node["mounts"])
    primary_args = _stage(cfg, plan, tmp_path)[0]
    listed = Path(primary_args[primary_args.index("--files-from") + 1]).read_bytes()
    assert listed == b"".join(os.fsencode(e) + b"\0" for e in plan.copies[0].entries)
    assert "evil\n.." in plan.copies[0].entries and ".." not in plan.copies[0].entries


def test_unstaged_source_in_ram_still_gets_the_headroom_check(tmp_path, node):
    # Copilot review on PR #7: stage_weights: false left a tmpfs-resident
    # source (e.g. /dev/shm/Ergo) out of the plan, so MemAvailable was never
    # compared with ram_headroom_gb.
    import shutil as sh
    source = Path(node["shm"]) / "Ergo"
    sh.move(str(make_ergo(tmp_path / "build")), str(source))
    cfg = _ergo_config(source, [node["tmp"]], stage_weights=False)
    low = tmp_path / "meminfo_low"
    low.write_text(f"MemAvailable: {100 * GB // 1024} kB\n")
    plan = plan_staging(cfg, node["mounts"])
    assert plan.copies == []
    with pytest.raises(StagingError, match=r"below ram_headroom_gb \(200 GB\)"):
        check_capacity(plan, cfg, node["mounts"], str(low))


def test_unstaged_source_on_disk_skips_the_headroom_check(tmp_path, node):
    low = tmp_path / "meminfo_low"
    low.write_text(f"MemAvailable: {10 * GB // 1024} kB\n")
    cfg = _ergo_config(make_ergo(tmp_path / "lus"), [node["tmp"]], stage_weights=False)
    assert check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], str(low)) == []


def _linked_checkpoint(root: Path) -> Path:
    """A plain checkpoint with a shard symlinked to outside it, and an in-tree link."""
    blobs = root / "blobs"
    blobs.mkdir(parents=True)
    with open(blobs / "shard2", "wb") as f:
        f.truncate(5_000_000)
    ckpt = root / "models" / "Ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}")
    with open(ckpt / "model-00001-of-00002.safetensors", "wb") as f:
        f.truncate(3_000_000)
    (ckpt / "model-00002-of-00002.safetensors").symlink_to("../../blobs/shard2")
    (ckpt / "alias.json").symlink_to("config.json")
    return ckpt


def test_shards_linked_from_outside_the_checkpoint_are_dereferenced(tmp_path, node):
    # Copilot review on PR #7: a shard symlinked to outside the source dir was
    # staged as the link itself, which dangles on the nodes, and counted as 0 bytes.
    ckpt = _linked_checkpoint(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"]])
    plan = plan_staging(cfg, node["mounts"])
    by_kind = {c.dereference: c for c in plan.copies}
    assert by_kind[True].entries == ["model-00002-of-00002.safetensors"]
    assert by_kind[True].nbytes == 5_000_000  # the target's size
    assert by_kind[False].entries == ["alias.json", "config.json", "model-00001-of-00002.safetensors"]
    assert {c.target for c in plan.copies} == {f"{node['tmp']}/Ckpt"}
    (plain_args, deref_args) = sorted(_stage(cfg, plan, tmp_path), key=lambda a: "--dereference" in a)
    assert "--dereference" in deref_args and "--dereference" not in plain_args


def test_linked_shards_are_placed_like_other_shards(tmp_path, node):
    ckpt = _linked_checkpoint(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    plan = plan_staging(cfg, node["mounts"])
    placed = {e: c for c in plan.copies for e in c.entries}
    assert placed["model-00002-of-00002.safetensors"].dereference
    assert sum(c.nbytes for c in plan.copies) == 8_000_000 + 2  # both shards plus config.json


def test_absolute_links_inside_the_checkpoint_are_dereferenced(tmp_path, node):
    # Copilot review on PR #7: an absolute link to another file inside the
    # source was kept as a link, so the staged model still read the source FS.
    ckpt = _linked_checkpoint(tmp_path)
    (ckpt / "blob").mkdir()
    with open(ckpt / "blob" / "shard3", "wb") as f:
        f.truncate(2_000_000)
    (ckpt / "model-00003-of-00003.safetensors").symlink_to(ckpt / "blob" / "shard3")  # absolute
    plan = plan_staging(_ergo_config(ckpt, [node["tmp"]]), node["mounts"])
    deref = next(c for c in plan.copies if c.dereference)
    assert "model-00003-of-00003.safetensors" in deref.entries
    kept = next(c for c in plan.copies if not c.dereference)
    assert "alias.json" in kept.entries  # a relative in-tree link stays a link


def test_symlinked_single_file_source_is_copied_through_the_link(tmp_path, node):
    # Copilot review on PR #7: a symlink to a single file (e.g. a GGUF) was
    # archived as the link itself and dangled on the nodes.
    real = tmp_path / "weights" / "model-v2.gguf"
    real.parent.mkdir()
    with open(real, "wb") as f:
        f.truncate(4_000_000)
    link = tmp_path / "model.gguf"
    link.symlink_to("weights/model-v2.gguf")
    cfg = AegisConfig(hf_home=f"{node['tmp']}/hf_home", models=[ModelConfig(model="m", model_source=str(link))])
    (copy,) = plan_staging(cfg, node["mounts"]).copies
    assert copy.dereference and copy.entries is None and copy.nbytes == 4_000_000
    (args,) = _stage(cfg, plan_staging(cfg, node["mounts"]), tmp_path)
    assert args == ["--dereference", str(link), f"{node['tmp']}/hf_home/hub"]


# -- concurrent streams (stage_streams) -------------------------------------------

def test_listed_copies_split_into_balanced_parts(tmp_path, node):
    ckpt = make_ergo(tmp_path)
    plan = plan_staging(_ergo_config(ckpt, [node["tmp"], node["shm"]]), node["mounts"])
    for copy in plan.copies:
        parts = staging.split_copy(copy, 4)
        assert len(parts) == 4 and all(p.entries for p in parts)
        assert sorted(e for p in parts for e in p.entries) == sorted(copy.entries)  # each entry once
        assert sum(p.nbytes for p in parts) == copy.nbytes
        for p in parts:
            assert p.nbytes == sum(staging.entry_bytes(ckpt / e) for e in p.entries)
            assert (p.source, p.target, p.no_root_write, p.dereference) == \
                   (copy.source, copy.target, copy.no_root_write, copy.dereference)
        # Within one 9.7 GB shard of each other (77.7 to 80.9 GB of a 312 GB half).
        assert max(p.nbytes for p in parts) - min(p.nbytes for p in parts) < 9.7 * GB


def test_split_never_makes_an_empty_part(tmp_path):
    # Links are sent as links and weigh nothing: placed by bytes alone they
    # would pile onto one part and leave others empty.
    src = tmp_path / "ckpt"
    src.mkdir()
    (src / "model.safetensors").write_bytes(b"x" * 1000)
    for name in ("a.json", "b.json", "c.json"):
        (src / name).symlink_to("model.safetensors")
    copy = staging.Copy(src, "/tmp/ckpt", 1000, entries=sorted(os.listdir(src)))
    parts = staging.split_copy(copy, 8)  # more streams than entries
    assert sorted(p.entries for p in parts) == [["a.json"], ["b.json"], ["c.json"], ["model.safetensors"]]
    assert sorted(p.nbytes for p in parts) == [0, 0, 0, 1000]


def test_whole_tree_copies_and_one_stream_are_not_split(tmp_path, node):
    tree = make_hf_cache(tmp_path)
    cfg = AegisConfig(hf_home=f"{node['tmp']}/hf_home", stage_streams=4,
                      models=[ModelConfig(model="openai/gpt-oss-20b", model_source=str(tree))])
    (copy,) = plan_staging(cfg, node["mounts"]).copies
    assert copy.entries is None and staging.split_copy(copy, 4) == [copy]
    listed = plan_staging(_ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]]), node["mounts"]).copies[0]
    assert staging.split_copy(listed, 1) == [listed]


def test_dereferenced_entries_are_split_by_their_targets(tmp_path, node):
    ckpt = _linked_checkpoint(tmp_path)  # model-00002 links to a 5 MB blob outside the checkpoint
    with open(tmp_path / "blobs" / "shard3", "wb") as f:
        f.truncate(7_000_000)
    (ckpt / "model-00003-of-00003.safetensors").symlink_to("../../blobs/shard3")
    plan = plan_staging(_ergo_config(ckpt, [node["tmp"]]), node["mounts"])
    deref = next(c for c in plan.copies if c.dereference)
    parts = staging.split_copy(deref, 2)
    assert sorted((p.entries, p.nbytes) for p in parts) == [
        (["model-00002-of-00002.safetensors"], 5_000_000), (["model-00003-of-00003.safetensors"], 7_000_000)]
    assert all(p.dereference for p in parts)


def test_one_stage_dir_is_listed_when_several_streams_can_split_it(tmp_path, node):
    # Copied whole, a checkpoint for a single stage dir would be one stream
    # however many were allowed; listed, it splits like a multi-dir copy.
    ckpt = make_ergo(tmp_path)
    whole = plan_staging(_ergo_config(ckpt, [node["tmp"]]), node["mounts"])
    cfg = _ergo_config(ckpt, [node["tmp"]])
    cfg.stage_streams = 4
    listed = plan_staging(cfg, node["mounts"])
    (copy,) = listed.copies
    assert (copy.target, copy.entries) == (f"{node['tmp']}/Ergo", sorted(os.listdir(ckpt)))
    assert copy.nbytes == whole.copies[0].nbytes and listed.usage == whole.usage and listed.links == {}
    assert len(staging.split_copy(copy, 4)) == 4


class _Clock:
    """time.monotonic and time.sleep on a fake clock: only sleeping advances it."""
    def __init__(self, interrupt_at=None):
        self.now, self.interrupt_at = 0.0, interrupt_at

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        if self.interrupt_at is not None and self.now >= self.interrupt_at:
            raise KeyboardInterrupt
        self.now += seconds


class _Bcast:
    """One broadcast's mpiexec, running `duration` seconds of the fake clock."""
    def __init__(self, clock, args, duration, code=0, stubborn=False):
        self.clock, self.args, self.code, self.stubborn = clock, args, code, stubborn
        self.started, self.end = clock.now, clock.now + duration
        self.returncode = self.killed_at = None
        self.terminated = self.killed = False

    def poll(self):
        if self.returncode is None and self.clock.now >= self.end:
            self.returncode = self.code
        return self.returncode

    def terminate(self):
        self.terminated = True
        if not self.stubborn:  # mpiexec forwards SIGTERM to its ranks
            self.returncode = -15

    def kill(self):
        self.killed, self.killed_at, self.returncode = True, self.clock.now, -9

    def wait(self, timeout=None):
        if self.poll() is None and timeout:
            self.clock.now = min(self.end, self.clock.now + timeout)  # blocks up to timeout
        if self.poll() is None:
            raise subprocess.TimeoutExpired("mpiexec", timeout)
        return self.returncode


def _stage_in_streams(cfg, plan, tmp_path, durations=(), codes=(), interrupt_at=None, unstartable=None,
                      outputs=()):
    """stage_weights with mpiexec faked. The i-th broadcast started runs
    durations[i] seconds (default 10), prints outputs[i] (default nothing)
    and exits with codes[i] (default 0); the one numbered `unstartable`
    cannot be started (fork fails).
    Returns the broadcasts in start order, the links broadcasts as (time,
    args, the copies' exit codes then), the most running at once, and how
    stage_weights ended: None, its exit code, or the exception's name."""
    cfg.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
    clock = _Clock(interrupt_at)
    procs, links, peak = [], [], [0]

    def popen(cmd, env, stdin, stdout=None, stderr=None):
        assert cmd[:6] == BCAST and stdin == subprocess.DEVNULL
        if stdout is not None and len(procs) < len(outputs):
            stdout.write(outputs[len(procs)])
        logged = stdout is not None and stderr == subprocess.STDOUT
        assert env["MPIR_CVAR_CH4_OFI_MAX_NICS"] == "4"
        peak[0] = max(peak[0], 1 + sum(p.returncode is None for p in procs))
        i = len(procs)
        if i == unstartable:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        procs.append(_Bcast(clock, cmd[6:], durations[i] if i < len(durations) else 10,
                            codes[i] if i < len(codes) else 0))
        procs[-1].logged = logged  # its stdout and stderr both go to a log
        return procs[-1]

    def run(cmd, env):  # sequential: the shard links, then the finalize pass
        links.append((clock.now, cmd[6:] if cmd[:6] == BCAST else cmd, [p.returncode for p in procs]))
        return MagicMock(returncode=0)

    code = None
    with patch.object(launcher, "_ensure_bcast", return_value=Path("/x/bcast")), \
         patch.object(launcher.subprocess, "Popen", side_effect=popen), \
         patch.object(launcher.subprocess, "run", side_effect=run), \
         patch.object(launcher.time, "monotonic", clock.monotonic), \
         patch.object(launcher.time, "sleep", clock.sleep):
        try:
            launcher.stage_weights(cfg, plan)
        except SystemExit as exc:
            code = exc.code
        except (KeyboardInterrupt, OSError) as exc:
            code = type(exc).__name__
    return procs, links, peak[0], code


def _listed(args) -> list[str]:
    return Path(args[args.index("--files-from") + 1]).read_bytes().decode().split("\0")[:-1]


def test_one_stream_keeps_todays_commands_order_and_output(tmp_path, node, capsys):
    ckpt = make_ergo(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    assert cfg.stage_streams == 1
    plan = plan_staging(cfg, node["mounts"])
    finalize = []
    with patch.object(launcher.subprocess, "Popen", side_effect=AssertionError("ran concurrently")), \
         patch.object(launcher.time, "monotonic", side_effect=itertools.count(0, 2.5)):
        calls = _stage(cfg, plan, tmp_path, finalize)
    stage, tmp_ergo, shm_ergo = tmp_path / "run" / "stage", f"{node['tmp']}/Ergo", f"{node['shm']}/Ergo"
    # Since PR #8's review, listed copies fill private dirs, which get their
    # mode (the source dir's) in one pass on every node at the end.
    assert calls == [
        ["--private", "--files-from", str(stage / "0_Ergo.list"), str(ckpt), tmp_ergo],
        ["--private", "--files-from", str(stage / "1_Ergo.list"), str(ckpt), shm_ergo],
        [str(stage / "links" / "Ergo"), node["tmp"]],
    ]
    mode = stat.S_IMODE(ckpt.stat().st_mode)
    assert finalize == [{"path": tmp_ergo, "mode": mode, "resident": False},
                        {"path": shm_ergo, "mode": mode, "resident": False}]
    first, second = (c.nbytes / GB for c in plan.copies)
    assert capsys.readouterr().err.splitlines() == [
        f"Staging weights: {ckpt} -> {tmp_ergo} ({first:.1f} GB)",
        f"Weight staging complete for {ckpt} -> {tmp_ergo} (2.5s).",
        f"Staging weights: {ckpt} -> {shm_ergo} ({second:.1f} GB)",
        f"Weight staging complete for {ckpt} -> {shm_ergo} (2.5s).",
        f"Linking {len(plan.links[tmp_ergo])} shard(s) into {tmp_ergo}",
        f"Weight staging complete for shard links in {tmp_ergo} (2.5s).",
        "All weight staging complete.",
    ]


def test_streams_run_at_most_n_at_once_and_report_as_they_finish(tmp_path, node, capsys):
    ckpt = make_ergo(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    cfg.stage_streams = 3
    plan = plan_staging(cfg, node["mounts"])
    procs, links, peak, code = _stage_in_streams(cfg, plan, tmp_path, durations=[30, 10, 20, 25, 5, 15])
    assert code is None and peak == 3 and len(procs) == 6 and all(p.returncode == 0 for p in procs)
    # A free stream is refilled at once, not when a whole wave is done.
    assert [p.started for p in procs] == [0, 0, 0, 10, 20, 25]
    # The parts are taken in turns from the two copies, so both dirs fill at once.
    assert [p.args[-1] for p in procs] == [f"{node['tmp']}/Ergo", f"{node['shm']}/Ergo"] * 3
    err = capsys.readouterr().err.splitlines()
    finished = [line for line in err if line.startswith("Weight staging complete for ")]
    assert len(finished) == 7  # six parts, then the shard links
    # Reported in the order they finished: parts 1/3 to shm (t=10), 2/3 to tmp (20), ...
    expected = [(1, 10, "shm"), (2, 20, "tmp"), (3, 5, "tmp"), (1, 30, "tmp"), (2, 25, "shm"), (3, 15, "shm")]
    for line, (n, (part, secs, d)) in zip(finished, enumerate(expected, 1)):
        label = f"{ckpt} -> {node[d]}/Ergo, part {part}/3"
        assert line.startswith(f"Weight staging complete for {label} ({secs:.1f}s, ")
        assert line.endswith(f" GB/s; {n}/6 done).")
    total = sum(c.nbytes for c in plan.copies) / GB
    assert f"Weight staging complete: {total:.1f} GB in 40.0s with 3 stream(s) ({total / 40:.2f} GB/s)." in err
    assert err[-1] == "All weight staging complete."


@pytest.mark.parametrize("dirs", [["tmp"], ["tmp", "shm"]])
def test_each_part_lists_its_own_entries_once(tmp_path, node, dirs):
    ckpt = make_ergo(tmp_path)
    cfg = _ergo_config(ckpt, [node[d] for d in dirs])
    cfg.stage_streams = 4
    plan = plan_staging(cfg, node["mounts"])
    procs, _, _, code = _stage_in_streams(cfg, plan, tmp_path)
    assert code is None and len(procs) == 4 * len(dirs)
    listings = [p.args[p.args.index("--files-from") + 1] for p in procs]
    assert len(set(listings)) == len(listings)  # one file per part
    assert all(Path(f).parent == tmp_path / "run" / "stage" for f in listings)
    for copy in plan.copies:
        parts = [p for p in procs if p.args[-1] == copy.target]
        assert all(p.args[-2] == str(ckpt) and _listed(p.args) for p in parts)  # never empty
        assert sorted(e for p in parts for e in _listed(p.args)) == sorted(copy.entries)  # each entry once


def test_links_are_staged_after_every_copy(tmp_path, node):
    ckpt = make_ergo(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    cfg.stage_streams = 4
    plan = plan_staging(cfg, node["mounts"])
    procs, links, _, _ = _stage_in_streams(cfg, plan, tmp_path, durations=[40, 10, 10, 10, 10, 10, 10, 10])
    (when, args, codes), (_, finalize, codes_then) = links
    assert codes == [0] * 8 and when >= max(p.end for p in procs)
    assert args == [str(tmp_path / "run" / "stage" / "links" / "Ergo"), node["tmp"]]
    assert finalize[:7] == [*FINALIZE, launcher._FINALIZE] and codes_then == [0] * 8  # the modes, after the links


def test_whole_tree_copy_is_one_stream_beside_the_split_ones(tmp_path, node):
    tree, ckpt = make_hf_cache(tmp_path), make_ergo(tmp_path)
    cfg = AegisConfig(hf_home=f"{node['tmp']}/hf_home", stage_dirs=[node["tmp"]], stage_streams=4, models=[
        ModelConfig(model="openai/gpt-oss-20b", model_source=str(tree)),
        ModelConfig(model="ergo", model_source=str(ckpt))])
    plan = plan_staging(cfg, node["mounts"])
    procs, _, peak, _ = _stage_in_streams(cfg, plan, tmp_path)
    assert procs[0].args == [str(tree), f"{node['tmp']}/hf_home/hub"]  # whole, and in the first wave
    assert [p.args[-1] for p in procs[1:]] == [f"{node['tmp']}/Ergo"] * 4 and peak == 4


def test_failed_stream_stops_the_others_and_exits(tmp_path, node, capsys):
    ckpt = make_ergo(tmp_path)
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    cfg.stage_streams = 4
    plan = plan_staging(cfg, node["mounts"])
    procs, links, _, code = _stage_in_streams(cfg, plan, tmp_path, durations=[30, 5, 30, 30], codes=[0, 1])
    assert code == 1
    assert len(procs) == 4  # the other four parts never started
    assert [p.terminated for p in procs] == [True, False, True, True]
    assert all(p.returncode is not None for p in procs)  # none left running
    assert links == []
    err = capsys.readouterr().err
    assert f"Weight staging failed for {ckpt} -> {node['shm']}/Ergo, part 1/4 (exit code 1 after 5.0s)." in err
    assert "terminating 3 running broadcast(s); 4 not started." in err
    assert "All weight staging complete." not in err


def test_interrupt_stops_the_running_streams(tmp_path, node):
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    cfg.stage_streams = 2
    plan = plan_staging(cfg, node["mounts"])
    procs, links, _, code = _stage_in_streams(cfg, plan, tmp_path, interrupt_at=3)
    assert code == "KeyboardInterrupt" and len(procs) == 2
    assert all(p.terminated for p in procs) and links == []


def test_streams_are_stopped_if_another_cannot_start(tmp_path, node):
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    cfg.stage_streams = 4
    plan = plan_staging(cfg, node["mounts"])
    procs, links, _, code = _stage_in_streams(cfg, plan, tmp_path, unstartable=2)
    assert code == "BlockingIOError" and len(procs) == 2
    assert all(p.terminated for p in procs) and links == []


def test_every_concurrent_broadcast_has_its_own_label(tmp_path, node, capsys):
    # A dir's plain and dereferenced copies share source and target, so their
    # parts were labelled alike, and a failure could not say which one failed.
    ckpt = _linked_checkpoint(tmp_path)
    with open(tmp_path / "blobs" / "shard3", "wb") as f:
        f.truncate(7_000_000)
    (ckpt / "model-00003-of-00003.safetensors").symlink_to("../../blobs/shard3")
    cfg = _ergo_config(ckpt, [node["tmp"]])
    cfg.stage_streams = 2
    plan = plan_staging(cfg, node["mounts"])
    procs, _, _, code = _stage_in_streams(cfg, plan, tmp_path, codes=[0, 0, 0, 1])
    assert code == 1 and len(procs) == 4
    err = capsys.readouterr().err
    labels = [line[len("Staging weights: "):].rsplit(" (", 1)[0]
              for line in err.splitlines() if line.startswith(f"Staging weights: {ckpt}")]
    assert len(labels) == len(set(labels)) == 4
    assert f"Weight staging failed for {ckpt} -> {node['tmp']}/Ckpt, dereferenced, part 2/2 (exit code 1" in err


def test_parts_of_a_resident_copy_skip_the_root_write(tmp_path, node):
    import shutil as sh
    source = Path(node["shm"]) / "Ergo"  # this node already holds the /dev/shm half
    sh.move(str(make_ergo(tmp_path / "build")), str(source))
    cfg = _ergo_config(source, [node["tmp"], node["shm"]])
    cfg.stage_streams = 2
    procs, links, _, code = _stage_in_streams(cfg, plan_staging(cfg, node["mounts"]), tmp_path)
    assert code is None and len(procs) == 4
    assert [p.args[0] == "--no-root-write" for p in procs] == [p.args[-1] == str(source) for p in procs]
    assert sum(p.args[0] == "--no-root-write" for p in procs) == 2
    # ... and the finalize pass leaves the first node's copy, the source itself, as it is.
    final = links[-1][1]
    assert final[:7] == [*FINALIZE, launcher._FINALIZE]
    assert {d["path"]: d["resident"] for d in json.loads(final[7])} == {f"{node['tmp']}/Ergo": False, str(source): True}


def test_broadcast_that_ignores_sigterm_is_killed_after_the_grace_period():
    clock = _Clock()
    polite, stubborn = _Bcast(clock, [], 100), _Bcast(clock, [], 100, stubborn=True)
    with patch.object(launcher.time, "monotonic", clock.monotonic):
        launcher._stop_broadcasts([polite, stubborn])
    assert polite.terminated and not polite.killed and polite.returncode == -15
    assert stubborn.terminated and stubborn.killed and stubborn.returncode == -9
    assert stubborn.killed_at == launcher._STOP_GRACE


def test_a_second_interrupt_kills_what_is_left():
    clock = _Clock()
    interrupted, stubborn = _Bcast(clock, [], 100, stubborn=True), _Bcast(clock, [], 100, stubborn=True)

    def wait(timeout=None):  # Ctrl-C again while Aegis waits for the first one
        raise KeyboardInterrupt
    interrupted.wait = wait
    with patch.object(launcher.time, "monotonic", clock.monotonic), pytest.raises(KeyboardInterrupt):
        launcher._stop_broadcasts([interrupted, stubborn])
    assert interrupted.killed and stubborn.killed and clock.now == 0


def test_listed_copies_give_their_dirs_the_source_mode(tmp_path, node):
    # Copilot review on PR #8 (P1): a listed archive holds a dir's entries, not
    # the dir, so bcast created the target 0777 less the umask, and a 0700
    # checkpoint was staged readable by everyone. A whole-tree copy keeps 0700.
    # The final links broadcast also gave the served dir its tree's mode.
    ckpt = make_ergo(tmp_path)
    ckpt.chmod(0o700)
    cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
    finalize = []
    primary, secondary, links = _stage(cfg, plan_staging(cfg, node["mounts"]), tmp_path, finalize)
    assert primary[0] == secondary[0] == "--private" and "--private" not in links
    assert stat.S_IMODE(os.stat(links[0]).st_mode) == 0o700  # the served dir stays private until the end
    assert [d["mode"] for d in finalize] == [0o700, 0o700]
    cfg = _ergo_config(ckpt, [node["tmp"]])
    cfg.stage_streams = 4  # one stage dir, split: listed too
    procs, links, _, _ = _stage_in_streams(cfg, plan_staging(cfg, node["mounts"]), tmp_path)
    assert len(procs) == 4 and all(p.args[0] == "--private" for p in procs)
    ((_, final, _),) = links
    assert json.loads(final[7]) == [{"path": f"{node['tmp']}/Ergo", "mode": 0o700, "resident": False}]
    cfg.stage_streams = 1  # copied whole: tar keeps the mode itself, and there is nothing to finish
    finalize = []
    (whole,) = _stage(cfg, plan_staging(cfg, node["mounts"]), tmp_path, finalize)
    assert whole == [str(ckpt), node["tmp"]] and finalize == []


def test_ram_check_counts_the_concurrent_broadcast_buffers(tmp_path, node):
    # Copilot review on PR #8 (P2): the RAM check counted the staged data but
    # not the 1 GiB buffer each running broadcast holds on every node.
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    in_ram = sum(plan_staging(cfg, node["mounts"]).usage.values())
    meminfo = tmp_path / "meminfo_tight"  # 5 GB beyond the data and the headroom: 4 buffers fit, 8 do not
    meminfo.write_text(f"MemAvailable: {(in_ram + 205 * GB) // 1024} kB\n")
    cfg.stage_streams = 4
    summary = check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], str(meminfo))
    assert summary[-1].endswith("; 4 broadcast buffer(s) take 4.3 GB more while staging")
    cfg.stage_streams = 8
    with pytest.raises(StagingError, match=r"8 concurrent broadcast\(s\) hold 8\.6 GB of buffers .*"
                                           r"leave 196\.\d GB .* below ram_headroom_gb \(200 GB\)") as err:
        check_capacity(plan_staging(cfg, node["mounts"]), cfg, node["mounts"], str(meminfo))
    assert "lower stage_streams" in str(err.value)


def test_the_buffer_counted_is_the_one_bcast_allocates():
    from tests.helpers import REPO_ROOT
    source = (REPO_ROOT / "tools" / "bcast.c").read_text()
    shift = int(re.search(r"#define BUFFER_SIZE \(1L << (\d+)\)", source).group(1))
    assert staging.BCAST_BUFFER == 1 << shift


def test_a_read_only_checkpoint_gets_its_mode_after_every_writer(tmp_path, node):
    # Copilot review on PR #8 (P1): a listed copy got the source's mode before
    # tar ran, and the links tree before its links were made, so a readable
    # 0555 checkpoint could not be staged. Now listed copies fill private dirs
    # (bcast --private) and one pass on every node sets the final modes after
    # all the copies and the links.
    ckpt = make_ergo(tmp_path)
    ckpt.chmod(0o555)
    try:
        cfg = _ergo_config(ckpt, [node["tmp"], node["shm"]])
        cfg.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
        calls = []
        run = lambda cmd, env: calls.append(cmd) or MagicMock(returncode=0)  # noqa: E731
        with patch.object(launcher, "_ensure_bcast", return_value=Path("/x/bcast")), \
             patch.object(launcher.subprocess, "run", side_effect=run):
            launcher.stage_weights(cfg, plan_staging(cfg, node["mounts"]))
        *copies, links, finalize = calls
        assert [c[6] for c in copies] == ["--private", "--private"] and "--private" not in links
        tree = Path(links[6])
        assert stat.S_IMODE(tree.stat().st_mode) == 0o700 and len(os.listdir(tree)) == 32
        assert finalize[:7] == ["mpiexec", "-ppn", "1", sys.executable, "-I", "-c", launcher._FINALIZE]
        assert json.loads(finalize[7]) == [
            {"path": f"{node['tmp']}/Ergo", "mode": 0o555, "resident": False},
            {"path": f"{node['shm']}/Ergo", "mode": 0o555, "resident": False},
        ]
    finally:
        ckpt.chmod(0o755)


def test_links_leave_a_resident_served_dir_on_the_first_node(tmp_path, node):
    # The first node already holds the served dir as the source itself, every
    # shard included. Extracting the links there replaced the source's shards
    # with links into the other stage dir, and gave the dir the links tree's mode.
    import shutil as sh
    source = Path(node["tmp"]) / "Ergo"
    sh.move(str(make_ergo(tmp_path / "build")), str(source))
    node["used"][node["tmp"]] = 626 * GB  # the source fills /tmp here, so shards spill to /dev/shm
    cfg = _ergo_config(source, [node["tmp"], node["shm"]])
    plan = plan_staging(cfg, node["mounts"])
    assert plan.links[str(source)]
    *_, links = _stage(cfg, plan, tmp_path)
    assert links == ["--no-root-write", str(tmp_path / "run" / "stage" / "links" / "Ergo"), node["tmp"]]


LE_POOLS = "start failed on x4204c4s1b0n0: CXI alloc failed on cxi0: no LE pools available\n"


@pytest.mark.parametrize("output,hinted", [(LE_POOLS, True), ("tar: model-00007: Cannot open\n", False)])
def test_a_failed_stream_shows_its_output_and_names_nic_exhaustion(tmp_path, node, capsys, output, hinted):
    # Aurora job 9159963: with 16 streams, starting them failed on a node with
    # "CXI alloc failed ... no LE pools available": 16 mpiexec applications at
    # once used up the Slingshot NICs' resources. Each stream's output now goes
    # to a log and is shown when it ends; that error adds a hint.
    cfg = _ergo_config(make_ergo(tmp_path), [node["tmp"], node["shm"]])
    cfg.stage_streams = 16
    plan = plan_staging(cfg, node["mounts"])
    ok = "bcast: Transferred 18.10 GiB in 30.00 seconds (0.60 GiB/s)\n"
    procs, _, _, code = _stage_in_streams(cfg, plan, tmp_path, durations=[30, 0.5], codes=[0, 127],
                                          outputs=[ok, output])
    assert code == 1 and all(p.logged for p in procs)
    err = capsys.readouterr().err
    failed = err.index("Weight staging failed for")
    assert f"    {output.strip()}" in err[failed:]  # the failed stream's output, under its line
    assert ("lower stage_streams" in err) == hinted
    log = tmp_path / "run" / "stage" / "1_Ergo.log"
    assert log.read_text() == output  # kept for a look later
