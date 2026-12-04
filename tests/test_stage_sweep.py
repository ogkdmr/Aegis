"""tools/stage_sweep.py: what it deletes, what it evicts, and how a sweep runs."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from aegis.config import AegisConfig
from aegis.staging import Copy, StagePlan

TOOL = Path(__file__).resolve().parents[1] / "tools" / "stage_sweep.py"


@pytest.fixture(scope="module")
def sweep():
    spec = importlib.util.spec_from_file_location("stage_sweep", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _plan(*targets: str, links=()) -> StagePlan:
    return StagePlan(copies=[Copy(Path("/lus/x/Ergo"), t, 1) for t in targets],
                     links={d: {} for d in links})


def test_deletes_only_strictly_inside_the_stage_roots(sweep):
    plan = _plan("/tmp/Ergo", "/dev/shm/Ergo", links=["/tmp/Ergo"])
    assert sweep.staged_paths(plan, ["/tmp", "/dev/shm"]) == ["/dev/shm/Ergo", "/tmp/Ergo"]
    for bad in ("/tmp", "/tmp/", "/tmp/../etc", "/tmpx/Ergo", "/home/me/Ergo"):
        with pytest.raises(SystemExit, match="refusing to delete"):
            sweep.staged_paths(_plan(bad), ["/tmp", "/dev/shm"])


def test_source_files_follow_entries_trees_and_links(sweep, tmp_path):
    src = tmp_path / "Ergo"
    (src / "sub").mkdir(parents=True)
    for name in ("a.safetensors", "b.safetensors", "config.json", "sub/x.txt"):
        (src / name).write_text("x")
    (src / "link.json").symlink_to(src / "config.json")
    listed = StagePlan(copies=[Copy(src, "/tmp/Ergo", 2, entries=["a.safetensors", "sub", "link.json"])])
    assert sorted(p.name for p in sweep.source_files(listed)) == ["a.safetensors", "link.json", "x.txt"]
    whole = StagePlan(copies=[Copy(src, "/tmp/Ergo", 5)])
    assert sorted(p.name for p in sweep.source_files(whole)) == [
        "a.safetensors", "b.safetensors", "config.json", "link.json", "x.txt"]


def test_evict_skips_files_it_cannot_open(sweep, tmp_path):
    f = tmp_path / "shard"
    f.write_bytes(b"x" * 8192)
    sweep.evict([f, tmp_path / "missing"])  # no error
    assert sweep.cached_gb() >= 0


def test_clean_runs_rm_on_every_node_and_fails_loudly(sweep, monkeypatch):
    calls = []
    monkeypatch.setattr(sweep.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    sweep.clean(["/dev/shm/Ergo", "/tmp/Ergo"])
    assert calls == [["mpiexec", "-ppn", "1", "rm", "-rf", "--", "/dev/shm/Ergo", "/tmp/Ergo"]]
    monkeypatch.setattr(sweep.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1))
    with pytest.raises(SystemExit, match="cleaning failed"):
        sweep.clean(["/tmp/Ergo"])


def test_a_sweep_runs_in_order_records_each_run_and_cleans_between(sweep, tmp_path, monkeypatch):
    cfg = AegisConfig(stage_dirs=["/tmp", "/dev/shm"])
    events = []
    monkeypatch.setattr(sweep, "load_config", lambda path: cfg)
    monkeypatch.setattr(sweep, "plan_staging", lambda c: _plan("/tmp/Ergo", "/dev/shm/Ergo"))
    monkeypatch.setattr(sweep, "evict", lambda files: events.append("evict"))
    monkeypatch.setattr(sweep, "stage_weights",
                        lambda c, plan: events.append(f"stage {c.stage_streams}"))
    monkeypatch.setattr(sweep, "clean", lambda paths: events.append(f"clean {' '.join(paths)}"))
    out = tmp_path / "sweep.jsonl"
    monkeypatch.setattr(sys, "argv", ["stage_sweep.py", "--config", "c.yaml", "--streams", "4,8",
                                      "--out", str(out), "--keep-last"])
    sweep.main()
    assert events == ["evict", "stage 4", "clean /dev/shm/Ergo /tmp/Ergo", "evict", "stage 8"]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["streams"] for r in rows] == [4, 8] and all(r["bytes"] == 2 for r in rows)
    assert cfg.endpoints_file == str(tmp_path / "endpoints.txt")  # its stage/ work dir goes beside --out


@pytest.mark.parametrize("streams", ["", "0", "4,-1"])
def test_streams_must_be_positive(sweep, monkeypatch, streams):
    monkeypatch.setattr(sys, "argv", ["stage_sweep.py", "--config", "c.yaml", "--streams", streams])
    with pytest.raises(SystemExit):
        sweep.main()
