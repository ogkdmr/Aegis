#!/usr/bin/env python3
"""Time Aegis weight staging at several stage_streams values, inside a PBS job.

    python tools/stage_sweep.py --config configs/ergo.yaml --streams 4,8,2 --out sweep.jsonl

For each N in --streams, in that order:

1. drop the source files' pages from this node's page cache (posix_fadvise
   DONTNEED, no root needed), so that every run reads Lustre cold and a later
   run is not sped up by what an earlier one cached;
2. stage the config's models with stage_streams=N through
   aegis.launcher.stage_weights: the same broadcasts to every node of the job
   that `aegis launch` runs;
3. record the wall time and GB/s, then delete the staged copies on every node
   (`mpiexec -ppn 1 rm -rf`, only on paths strictly inside the config's
   stage_dirs or hf_home), so the next run starts from nothing.

Run it on the job's head node, where the broadcasts' rank 0 reads the source;
it needs mpiexec and mpicc, as `aegis launch` does (tools/pbs_stage_sweep.sh
sets them up). Prints one line per run and writes JSON lines to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aegis.config import load_config
from aegis.launcher import stage_weights
from aegis.staging import GB, StagePlan, plan_staging


def cached_gb(meminfo: str = "/proc/meminfo") -> float:
    """This node's page cache ("Cached"), in GB."""
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith("Cached:"):
            return int(line.split()[1]) * 1024 / GB
    return float("nan")


def source_files(plan: StagePlan) -> list[Path]:
    """Every regular file the plan's copies read, symlinks followed."""
    files: list[Path] = []
    for copy in plan.copies:
        tops = [copy.source / e for e in copy.entries] if copy.entries is not None else [copy.source]
        for top in tops:
            if top.is_dir():
                files += [p for p in top.rglob("*") if p.is_file()]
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


def staged_paths(plan: StagePlan, roots: list[str]) -> list[str]:
    """The plan's targets and served dirs, each strictly inside one of *roots*.

    None may be, hold or lie inside a copy's source: a source already in a
    stage dir (e.g. /tmp/Ergo with stage_dirs [/tmp]) is its own target, and
    deleting it would lose the original.
    """
    paths = sorted({c.target for c in plan.copies} | set(plan.links))
    sources = sorted({os.path.realpath(c.source) for c in plan.copies})
    for p in paths:
        resolved = os.path.normpath(p)
        if not any(resolved.startswith(os.path.normpath(r) + os.sep) for r in roots):
            raise SystemExit(f"refusing to delete {p}: not inside {roots}")
        real = os.path.realpath(p)
        for source in sources:
            if os.path.commonpath([real, source]) in (real, source):
                raise SystemExit(f"refusing to delete {p}: it is, holds or lies inside the source {source}")
    return paths


def clean(paths: list[str]) -> None:
    """Delete *paths* on every node of the job."""
    cmd = ["mpiexec", "-ppn", "1", "rm", "-rf", "--", *paths]
    if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode != 0:
        raise SystemExit(f"cleaning failed: {' '.join(cmd)}")


def main() -> None:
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
        plan = plan_staging(config)
        if not plan.copies:
            raise SystemExit("nothing to stage: are the weights already in place?")
        paths = staged_paths(plan, roots)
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
            clean(paths)
    best = min(rows, key=lambda r: r["seconds"])
    print(f"SWEEP best: stage_streams={best['streams']} ({best['seconds']} s, {best['GBps']} GB/s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
