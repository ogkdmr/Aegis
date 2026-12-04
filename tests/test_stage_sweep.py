"""tools/stage_sweep.py: what it deletes, what it evicts, and how a sweep runs."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aegis.config import AegisConfig
from aegis.staging import Copy, StagePlan, StagingError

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


def test_clean_runs_the_guarded_delete_on_every_node_and_fails_loudly(sweep, monkeypatch):
    calls = []
    monkeypatch.setattr(sweep.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    sweep.clean(["/dev/shm/Ergo", "/tmp/Ergo"], ["/tmp", "/dev/shm"], ["/lus/x/Ergo"])
    ((cmd),) = calls
    assert cmd[:7] == ["mpiexec", "-ppn", "1", sys.executable, str(TOOL), "--delete-here", cmd[6]]
    assert json.loads(cmd[6]) == {"paths": ["/dev/shm/Ergo", "/tmp/Ergo"], "roots": ["/tmp", "/dev/shm"],
                                  "sources": ["/lus/x/Ergo"]}
    monkeypatch.setattr(sweep.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1))
    with pytest.raises(SystemExit, match="cleaning failed"):
        sweep.clean(["/tmp/Ergo"], ["/tmp"], [])


def test_a_sweep_runs_in_order_records_each_run_and_cleans_between(sweep, tmp_path, monkeypatch):
    cfg = AegisConfig(stage_dirs=["/tmp", "/dev/shm"])
    events = []
    monkeypatch.setattr(sweep, "load_config", lambda path: cfg)
    monkeypatch.setattr(sweep, "plan_staging", lambda c: _plan("/tmp/Ergo", "/dev/shm/Ergo"))
    monkeypatch.setattr(sweep, "check_capacity", lambda plan, c: events.append(f"check {c.stage_streams}") or [])
    monkeypatch.setattr(sweep, "require_fresh", lambda paths, roots, keep: events.append(f"fresh {' '.join(paths)}"))
    monkeypatch.setattr(sweep, "evict", lambda files: events.append("evict"))
    monkeypatch.setattr(sweep, "stage_weights",
                        lambda c, plan: events.append(f"stage {c.stage_streams}"))
    monkeypatch.setattr(sweep, "clean", lambda paths, roots, sources: events.append(f"clean {' '.join(paths)}"))
    out = tmp_path / "sweep.jsonl"
    monkeypatch.setattr(sys, "argv", ["stage_sweep.py", "--config", "c.yaml", "--streams", "4,8",
                                      "--out", str(out), "--keep-last"])
    sweep.main()
    assert events == ["check 4", "fresh /dev/shm/Ergo /tmp/Ergo", "evict", "stage 4", "clean /dev/shm/Ergo /tmp/Ergo",
                      "check 8", "fresh /dev/shm/Ergo /tmp/Ergo", "evict", "stage 8"]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["streams"] for r in rows] == [4, 8] and all(r["bytes"] == 2 for r in rows)
    assert cfg.endpoints_file == str(tmp_path / "endpoints.txt")  # its stage/ work dir goes beside --out


@pytest.mark.parametrize("streams", ["", "0", "4,-1"])
def test_streams_must_be_positive(sweep, monkeypatch, streams):
    monkeypatch.setattr(sys, "argv", ["stage_sweep.py", "--config", "c.yaml", "--streams", streams])
    with pytest.raises(SystemExit):
        sweep.main()


def test_a_source_is_never_deleted(sweep, tmp_path):
    # Copilot review on PR #8 (P1): with model_source /tmp/Ergo and stage_dirs
    # [/tmp], the copy is no_root_write and its target is the source itself,
    # so cleanup deleted the original on the head node.
    node_tmp = tmp_path / "tmp"
    resident = node_tmp / "Ergo"
    resident.mkdir(parents=True)
    plan = StagePlan(copies=[Copy(resident, str(resident), 1, no_root_write=True)])
    with pytest.raises(SystemExit, match=r"refusing to delete .*Ergo: .*source"):
        sweep.staged_paths(plan, [str(node_tmp)])
    nested = node_tmp / "models" / "Ergo"  # a target that holds a source
    nested.mkdir(parents=True)
    with pytest.raises(SystemExit, match="source"):
        sweep.staged_paths(StagePlan(copies=[Copy(nested, str(node_tmp / "models"), 1)]), [str(node_tmp)])
    with pytest.raises(SystemExit, match="source"):  # one inside a source
        sweep.staged_paths(StagePlan(copies=[Copy(resident, str(resident / "sub"), 1)]), [str(node_tmp)])
    # A source elsewhere in the stage dir is fine: its copy goes to another path.
    ok = StagePlan(copies=[Copy(nested, str(node_tmp / "Ergo2"), 1)])
    assert sweep.staged_paths(ok, [str(node_tmp)]) == [str(node_tmp / "Ergo2")]


def _shared_hub(tmp_path):
    """A node-local stage root whose hf_home/hub is a symlink to a shared dir."""
    root, shared = tmp_path / "node_tmp", tmp_path / "lus" / "hub"
    (shared / "models--x").mkdir(parents=True)
    (root / "hf_home").mkdir(parents=True)
    (root / "hf_home" / "hub").symlink_to(shared)
    return root, shared


def test_cleanup_paths_are_resolved_before_anything_is_staged(sweep, tmp_path):
    # Copilot review on PR #8 (P1): the containment check was lexical, so a
    # target under a symlinked parent (hf_home/hub -> a shared filesystem)
    # passed, and rm -rf deleted through the link.
    root, shared = _shared_hub(tmp_path)
    plan = StagePlan(copies=[Copy(Path("/lus/src/models--x"), f"{root}/hf_home/hub/models--x", 1)])
    with pytest.raises(SystemExit, match=f"not strictly inside .*{root.name}"):
        sweep.staged_paths(plan, [str(root)])
    assert (shared / "models--x").is_dir()


def _delete_here(tmp_path, paths, roots, sources=()):
    spec = json.dumps({"paths": [str(p) for p in paths], "roots": [str(r) for r in roots],
                       "sources": [str(s) for s in sources]})
    env = {**os.environ, "PYTHONPATH": str(TOOL.parents[1] / "src")}
    return subprocess.run([sys.executable, str(TOOL), "--delete-here", spec],
                          capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60)


def test_each_node_resolves_and_checks_what_it_deletes(sweep, tmp_path):
    root, shared = _shared_hub(tmp_path)
    staged = root / "Ergo"
    (staged / "sub").mkdir(parents=True)
    (staged / "sub" / "shard").write_text("x")
    outside = tmp_path / "lus" / "keep"
    outside.mkdir()
    link = root / "link"
    link.symlink_to(outside)  # removed itself, as rm -rf does, never what it points to
    run = _delete_here(tmp_path, [staged, link], [root])
    assert run.returncode == 0, run.stderr
    assert not staged.exists() and not link.is_symlink() and outside.is_dir()
    # A path that resolves outside the roots on this node is refused, and
    # nothing is deleted, the paths that are fine included.
    other = root / "Other"
    other.mkdir()
    run = _delete_here(tmp_path, [other, root / "hf_home" / "hub" / "models--x"], [root])
    assert run.returncode == 1 and "not strictly inside" in run.stderr
    assert other.is_dir() and (shared / "models--x").is_dir()
    # So is a source, even under a root.
    run = _delete_here(tmp_path, [other], [root], sources=[other])
    assert run.returncode == 1 and "source" in run.stderr and other.is_dir()


def test_a_plan_that_does_not_fit_is_never_staged(sweep, tmp_path, monkeypatch, capsys):
    # Copilot review on PR #8 (P2): unlike aegis launch, the sweep staged each
    # plan without check_capacity, so a model too big for the stage mounts or
    # the node's RAM started copying, and could fill tmpfs or run out of memory.
    staged = []
    monkeypatch.setattr(sweep, "load_config", lambda path: AegisConfig(stage_dirs=["/tmp"]))
    monkeypatch.setattr(sweep, "plan_staging", lambda c: _plan("/tmp/Ergo"))
    monkeypatch.setattr(sweep, "stage_weights", lambda c, plan: staged.append(c.stage_streams))

    def full(plan, config):
        raise StagingError("model weights do not fit on the node:\n  /tmp (tmpfs) needs 626.1 GB")
    monkeypatch.setattr(sweep, "check_capacity", full)
    monkeypatch.setattr(sys, "argv", ["stage_sweep.py", "--config", "c.yaml", "--streams", "8",
                                      "--out", str(tmp_path / "sweep.jsonl")])
    with pytest.raises(SystemExit, match="do not fit on the node") as exit_:
        sweep.main()
    assert staged == [] and str(exit_.value.code).startswith("Error: ")


def test_dereferenced_copies_evict_what_tar_reads_through_linked_dirs(sweep, tmp_path):
    # Copilot review on PR #8 (P2): Path.rglob does not descend into symlinked
    # dirs, but tar --dereference reads through them, so those files stayed
    # in the page cache and sped up the next run.
    src, blobs = tmp_path / "Ckpt", tmp_path / "blobs"
    (src / "shards").mkdir(parents=True)
    (blobs / "deep").mkdir(parents=True)
    (blobs / "deep" / "w.safetensors").write_text("x")
    (src / "shards" / "linked").symlink_to(blobs)          # a dir link inside an entry
    (blobs / "deep" / "up").symlink_to(blobs)              # and a cycle back up
    deref = StagePlan(copies=[Copy(src, "/tmp/Ckpt", 1, entries=["shards"], dereference=True)])
    files = sweep.source_files(deref)
    assert [p.name for p in files] == ["w.safetensors"]    # found once, despite the cycle
    plain = StagePlan(copies=[Copy(src, "/tmp/Ckpt", 1, entries=["shards"])])
    assert sweep.source_files(plain) == []                 # tar sends the link, not what it points to


@pytest.mark.skipif(shutil.which("zsh") is None, reason="needs zsh")
@pytest.mark.parametrize("relative", ["CONFIG", "AEGIS_PY"])
def test_pbs_script_resolves_relative_overrides_where_the_job_was_submitted(tmp_path, relative):
    # Copilot review on PR #8 (P2): the script cd's into its output dir first,
    # so CONFIG=configs/ergo_2node.yaml was looked up under
    # local_runs/stage_sweep/<jobid>/configs, and a relative AEGIS_PY failed.
    submit = tmp_path / "submit"
    (submit / "configs").mkdir(parents=True)
    (submit / "configs" / "x.yaml").write_text("models: []\n")
    (submit / "bin").mkdir()
    fake = submit / "bin" / "py"  # records its working dir and arguments
    fake.write_text('#!/bin/sh\n{ pwd; printf "%s\\n" "$@"; echo ---; } >> "$FAKE_PY_LOG"\n')
    fake.chmod(0o755)
    nodefile = tmp_path / "nodefile"
    nodefile.write_text("x1000c0s0b0n0\n")
    started = tmp_path / "home"  # PBS starts a job in the user's home, not where it was submitted
    started.mkdir()
    log = tmp_path / "py.log"
    env = {**os.environ, "PBS_O_WORKDIR": str(submit), "PBS_JOBID": "123.aurora-pbs", "PBS_NODEFILE": str(nodefile),
           "LAUNCH": "0", "STREAMS": "2", "FAKE_PY_LOG": str(log),
           "CONFIG": "configs/x.yaml" if relative == "CONFIG" else str(submit / "configs" / "x.yaml"),
           "AEGIS_PY": "bin/py" if relative == "AEGIS_PY" else str(fake)}
    run = subprocess.run(["zsh", str(TOOL.parent / "pbs_stage_sweep.sh")], env=env, cwd=started,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    calls = [c.strip("\n").split("\n") for c in log.read_text().split("---\n") if c.strip()]
    sweep_call = next(c for c in calls if any(a.endswith("stage_sweep.py") for a in c))
    config = sweep_call[sweep_call.index("--config") + 1]
    assert config == str(submit / "configs" / "x.yaml")


def _sweep_main(sweep, monkeypatch, tmp_path, config):
    """sweep.main() on *config* with the real planner, up to staging, which must not happen."""
    monkeypatch.setattr(sweep, "load_config", lambda path: config)
    monkeypatch.setattr(sweep, "check_capacity", lambda plan, c: [])
    monkeypatch.setattr(sweep, "require_fresh", lambda *a: None, raising=False)
    monkeypatch.setattr(sweep, "stage_weights", lambda c, plan: pytest.fail("staged"))
    monkeypatch.setattr(sys, "argv", ["stage_sweep.py", "--config", "c.yaml", "--streams", "2",
                                      "--out", str(tmp_path / "out" / "sweep.jsonl")])
    with pytest.raises(SystemExit) as exit_:
        sweep.main()
    return str(exit_.value.code)


def _checkpoint(root: Path) -> Path:
    ckpt = root / "Ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model-00001-of-00002.safetensors").write_text("w1")
    return ckpt


def test_a_model_served_in_place_from_a_target_is_protected(sweep, tmp_path, monkeypatch):
    # Copilot review on PR #8 (P1): only the staged copies' sources were
    # protected, so an unstaged model served from /tmp/Ckpt lost it to cleanup.
    from aegis.config import ModelConfig
    node_tmp = tmp_path / "node_tmp"
    in_place = _checkpoint(node_tmp)  # served from where the sweep would stage another copy
    cfg = AegisConfig(stage_dirs=[str(node_tmp)], models=[
        ModelConfig(model="a", model_source=str(_checkpoint(tmp_path / "lus"))),
        ModelConfig(model="b", model_source=str(in_place), stage_weights=False)])
    assert "source" in _sweep_main(sweep, monkeypatch, tmp_path, cfg)


def test_what_a_dereferenced_copy_reads_is_protected(sweep, tmp_path, monkeypatch):
    # Copilot review on PR #8 (P1): a shard linked to a file inside a target
    # is read through the link, then deleted with the target by cleanup.
    from aegis.config import ModelConfig
    node_tmp = tmp_path / "node_tmp"
    (node_tmp / "Ckpt").mkdir(parents=True)
    original = node_tmp / "Ckpt" / "original.bin"
    original.write_text("the only copy")
    ckpt = _checkpoint(tmp_path / "lus")
    (ckpt / "model-00002-of-00002.safetensors").symlink_to(original)
    cfg = AegisConfig(stage_dirs=[str(node_tmp)], models=[ModelConfig(model="a", model_source=str(ckpt))])
    assert "original.bin" in _sweep_main(sweep, monkeypatch, tmp_path, cfg)


def _fresh_here(tmp_path, paths, roots, sources=()):
    spec = json.dumps({"paths": [str(p) for p in paths], "roots": [str(r) for r in roots],
                       "sources": [str(x) for x in sources]})
    env = {**os.environ, "PYTHONPATH": str(TOOL.parents[1] / "src")}
    return subprocess.run([sys.executable, str(TOOL), "--fresh-here", spec],
                          capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60)


def test_each_node_checks_that_the_targets_are_new(sweep, tmp_path):
    # Copilot review on PR #8 (P1): cleanup deleted whole targets, so whatever
    # a target held before the sweep (files, cache snapshots) went too. The
    # sweep now stages only into targets that do not exist yet on any node.
    root = tmp_path / "node_tmp"
    root.mkdir()
    run = _fresh_here(tmp_path, [root / "Ergo"], [root])
    assert run.returncode == 0, run.stderr
    assert not (root / "Ergo").exists()
    (root / "Ergo").mkdir()
    (root / "Ergo" / "notes.txt").write_text("not the sweep's")
    run = _fresh_here(tmp_path, [root / "Ergo"], [root])
    assert run.returncode == 1 and "already exists" in run.stderr
    (root / "Link").symlink_to(tmp_path / "missing")  # a dangling link exists too
    assert _fresh_here(tmp_path, [root / "Link"], [root]).returncode == 1
    assert _fresh_here(tmp_path, [tmp_path / "elsewhere" / "Ergo"], [root]).returncode == 1  # outside the roots


def test_a_sweep_stops_before_staging_if_a_target_exists_on_a_node(sweep, tmp_path, monkeypatch):
    calls = []

    def mpiexec(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if "--fresh-here" in cmd else 0)
    monkeypatch.setattr(sweep.subprocess, "run", mpiexec)
    monkeypatch.setattr(sweep, "load_config", lambda path: AegisConfig(stage_dirs=["/tmp"]))
    monkeypatch.setattr(sweep, "plan_staging", lambda c: _plan("/tmp/Ergo"))
    monkeypatch.setattr(sweep, "check_capacity", lambda plan, c: [])
    monkeypatch.setattr(sweep, "stage_weights", lambda c, plan: pytest.fail("staged"))
    monkeypatch.setattr(sys, "argv", ["stage_sweep.py", "--config", "c.yaml", "--streams", "4",
                                      "--out", str(tmp_path / "sweep.jsonl")])
    with pytest.raises(SystemExit, match="already exists on a node"):
        sweep.main()
    ((cmd),) = calls
    assert cmd[:7] == ["mpiexec", "-ppn", "1", sys.executable, str(TOOL), "--fresh-here", cmd[6]]
    assert json.loads(cmd[6])["paths"] == ["/tmp/Ergo"]
