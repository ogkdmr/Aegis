#!/usr/bin/env python3
"""Time Aegis weight staging at several stage_streams values, inside a PBS job.

    python tools/stage_sweep.py --config configs/ergo.yaml --streams 4,8,2 --out sweep.jsonl

For each N in --streams, in that order:

1. plan the staging and check that it fits, as `aegis launch` does
   (check_capacity), and that no target exists yet on any node, so that the
   cleanup in step 3 deletes only what the sweep made; then drop the source
   files' pages from this node's page cache (posix_fadvise DONTNEED, no root
   needed), so that every run reads Lustre cold and a later run is not sped
   up by what an earlier one cached;
2. stage the config's models with stage_streams=N through
   aegis.launcher.stage_weights: the same broadcasts to every node of the job
   that `aegis launch` runs;
3. record the wall time and GB/s, then delete the staged copies on every node,
   so the next run starts from nothing. Each node runs this tool with
   --delete-here, which resolves the paths on that node and deletes only
   those strictly inside the config's stage_dirs or hf_home, and none that is
   or holds a copy's source (see refusals()).

Run it on the job's head node, where the broadcasts' rank 0 reads the source;
it needs mpiexec and mpicc, as `aegis launch` does (tools/pbs_stage_sweep.sh
sets them up). Prints one line per run and writes JSON lines to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from aegis.config import load_config
from aegis.launcher import stage_weights
from aegis.config import AegisConfig
from aegis.staging import GB, StagePlan, StagingError, check_capacity, plan_staging, source_path


def cached_gb(meminfo: str = "/proc/meminfo") -> float:
    """This node's page cache ("Cached"), in GB."""
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith("Cached:"):
            return int(line.split()[1]) * 1024 / GB
    return float("nan")


def _files_under(top: Path, follow: bool) -> list[Path]:
    """The regular files under *top*, through symlinked dirs too if *follow*
    (tar --dereference). Each dir is walked once, so a link back up cannot loop."""
    files, seen = [], set()
    for root, dirs, names in os.walk(top, followlinks=follow):
        st = os.stat(root)
        if (st.st_dev, st.st_ino) in seen:
            dirs[:] = []
            continue
        seen.add((st.st_dev, st.st_ino))
        files += [p for p in (Path(root, n) for n in names) if p.is_file()]
    return files


def source_files(plan: StagePlan) -> list[Path]:
    """Every regular file the plan's copies read: through symlinked dirs only
    for a --dereference copy, as tar does."""
    files: list[Path] = []
    for copy in plan.copies:
        tops = [copy.source / e for e in copy.entries] if copy.entries is not None else [copy.source]
        for top in tops:
            if top.is_dir():
                files += _files_under(top, copy.dereference)
            elif top.is_file():
                files.append(top)
    return files


def evict(files: list[Path]) -> None:
    """Drop the files' clean pages from this node's page cache."""
    for path in files:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _as_deleted(path: str) -> str | None:
    """What deleting *path* removes, its parent resolved on this node. Like
    rm, it removes a symlink itself, not what the link points to. None for a
    path that does not end in a name ("/tmp/", "x/..")."""
    head, name = os.path.split(path)
    return None if name in ("", ".", "..") else os.path.join(os.path.realpath(head or "."), name)


def _within(path: str, root: str) -> bool:
    return os.path.commonpath([path, root]) == root


def refusals(paths: list[str], roots: list[str], sources: list[str]) -> list[str]:
    """Why deleting each of *paths* on this node would be unsafe; none if it is safe.

    Everything is resolved on the node that deletes, so a symlinked parent
    (e.g. hf_home/hub linked to a shared filesystem) cannot lead outside: what
    is deleted must lie strictly inside a resolved root. It also must not be,
    hold or lie inside any of *sources*, resolved or as named: the models'
    sources and what they read through links (protected_paths()). A source
    already in a stage dir (e.g. /tmp/Ergo with stage_dirs [/tmp]) is its own
    target.
    """
    real_roots = [os.path.realpath(r) for r in roots]
    keep = sorted({os.path.realpath(s) for s in sources} | {d for d in map(_as_deleted, sources) if d})
    problems = []
    for p in paths:
        victim = _as_deleted(p)
        if victim is None or not any(_within(victim, r) and victim != r for r in real_roots):
            problems.append(f"refusing to delete {p}: {victim or p} is not strictly inside {real_roots}")
            continue
        held = [s for s in keep if _within(victim, s) or _within(s, victim)]
        if held:
            problems.append(f"refusing to delete {p}: it is, holds or lies inside {held[0]}, "
                            "a model's source or a file one reads through a link")
    return problems


def _link_targets(top: Path) -> set[str]:
    """Where the symlinks at and under *top* resolve, through linked dirs too,
    as tar --dereference reads them; each dir is walked once."""
    found = {os.path.realpath(top)} if top.is_symlink() else set()
    seen = set()
    for root, dirs, names in os.walk(top, followlinks=True):
        st = os.stat(root)
        if (st.st_dev, st.st_ino) in seen:
            dirs[:] = []
            continue
        seen.add((st.st_dev, st.st_ino))
        found |= {os.path.realpath(p) for p in (os.path.join(root, n) for n in dirs + names) if os.path.islink(p)}
    return found


def protected_paths(config: AegisConfig, plan: StagePlan) -> list[str]:
    """What a sweep must never delete: every configured model's source, staged
    or served in place, and whatever a --dereference copy reads through a link
    (e.g. a shard linked to a file in a stage dir)."""
    keep = {str(source_path(m)) for m in config.models if m.model_source}
    keep |= {str(c.source) for c in plan.copies}
    for c in plan.copies:
        if c.dereference:
            for top in [c.source / e for e in c.entries] if c.entries is not None else [c.source]:
                keep |= _link_targets(top)
    return sorted(keep)


def staged_paths(plan: StagePlan, roots: list[str], protected: list[str] = ()) -> list[str]:
    """The plan's targets and served dirs, checked on this node by refusals()
    against the copies' sources and *protected* (see protected_paths())."""
    paths = sorted({c.target for c in plan.copies} | set(plan.links))
    problems = refusals(paths, roots, sorted({str(c.source) for c in plan.copies} | set(protected)))
    if problems:
        raise SystemExit("\n".join(problems))
    return paths


def delete_here(paths: list[str], roots: list[str], sources: list[str]) -> int:
    """Delete *paths* on this node, unless refusals() finds any of them unsafe here."""
    problems = refusals(paths, roots, sources)
    if problems:
        print(f"{os.uname().nodename}: " + "\n".join(problems), file=sys.stderr)
        return 1
    for victim in map(_as_deleted, paths):
        if os.path.isdir(victim) and not os.path.islink(victim):
            shutil.rmtree(victim)
        elif os.path.lexists(victim):
            os.unlink(victim)
    return 0


def fresh_here(paths: list[str], roots: list[str], sources: list[str]) -> int:
    """0 if none of *paths* exists on this node, and refusals() would let them
    be deleted later: the sweep stages only into new targets, so that it
    deletes nothing it did not make."""
    problems = refusals(paths, roots, sources)
    problems += [f"{p} already exists" for p in paths if (d := _as_deleted(p)) and os.path.lexists(d)]
    if problems:
        print(f"{os.uname().nodename}: " + "\n".join(problems), file=sys.stderr)
        return 1
    return 0


def _on_every_node(mode: str, paths: list[str], roots: list[str], sources: list[str]) -> int:
    """Run this tool in *mode* (--fresh-here, --delete-here) once on every node of the job."""
    spec = json.dumps({"paths": paths, "roots": roots, "sources": sources})
    cmd = ["mpiexec", "-ppn", "1", sys.executable, str(Path(__file__).resolve()), mode, spec]
    return subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode


def require_fresh(paths: list[str], roots: list[str], sources: list[str]) -> None:
    """Exit unless *paths* are new on every node (fresh_here() there)."""
    if _on_every_node("--fresh-here", paths, roots, sources) != 0:
        raise SystemExit("refusing to sweep: a target already exists on a node, or may not be deleted (see "
                         "above). The sweep stages only into new targets, so that its cleanup deletes nothing "
                         "it did not make: remove them, or set other stage_dirs.")


def clean(paths: list[str], roots: list[str], sources: list[str]) -> None:
    """Delete *paths* on every node of the job: each node runs delete_here(),
    which checks them against its own filesystem first."""
    if _on_every_node("--delete-here", paths, roots, sources) != 0:
        raise SystemExit(f"cleaning failed on a node, for {paths}")


def main() -> int | None:
    if sys.argv[1:2] == ["--fresh-here"]:  # require_fresh() runs this on every node
        return fresh_here(**json.loads(sys.argv[2]))
    if sys.argv[1:2] == ["--delete-here"]:  # clean() runs this on every node
        return delete_here(**json.loads(sys.argv[2]))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--streams", default="4,8,2", help="comma-separated stage_streams values, run in order")
    ap.add_argument("--out", default="", help="JSON lines, one per run")
    ap.add_argument("--keep-last", action="store_true", help="leave the last run's copies staged")
    a = ap.parse_args()
    streams = [int(s) for s in a.streams.split(",") if s.strip()]
    if not streams or min(streams) < 1:
        raise SystemExit(f"--streams must list positive integers, got {a.streams!r}")

    config = load_config(a.config)
    out_dir = Path(a.out).resolve().parent if a.out else Path.cwd()
    config.endpoints_file = str(out_dir / "endpoints.txt")   # stage_weights works next to it
    roots = [*config.stage_dirs, config.hf_home]
    rows = []
    for i, n in enumerate(streams):
        config.stage_streams = n
        try:
            plan = plan_staging(config)
            # What aegis launch checks first: free space per mount, and RAM with the buffers.
            summary = check_capacity(plan, config)
        except StagingError as exc:
            raise SystemExit(f"Error: {exc}")
        if not plan.copies:
            raise SystemExit("nothing to stage: are the weights already in place?")
        print(f"Staging plan (per node, stage_streams={n}):", *(f"  {line}" for line in summary),
              sep="\n", flush=True)
        protected = protected_paths(config, plan)
        paths = staged_paths(plan, roots, protected)
        require_fresh(paths, roots, protected)
        files = source_files(plan)
        before = cached_gb()
        evict(files)
        row = {"streams": n, "copies": len(plan.copies), "files": len(files),
               "bytes": sum(c.nbytes for c in plan.copies),
               "cached_gb_before_evict": round(before, 1), "cached_gb_after_evict": round(cached_gb(), 1)}
        t0 = time.monotonic()
        stage_weights(config, plan)   # exits the process if a broadcast fails
        elapsed = time.monotonic() - t0
        row["seconds"] = round(elapsed, 1)
        row["GBps"] = round(row["bytes"] / GB / elapsed, 3) if elapsed > 0 else None
        rows.append(row)
        print("SWEEP " + json.dumps(row), flush=True)
        if a.out:
            Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
        if not (a.keep_last and i == len(streams) - 1):
            clean(paths, roots, protected)
    best = min(rows, key=lambda r: r["seconds"])
    print(f"SWEEP best: stage_streams={best['streams']} ({best['seconds']} s, {best['GBps']} GB/s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
