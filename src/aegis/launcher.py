"""Core orchestration: stage weights, launch vLLM instances."""

import errno
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, PackageLoader

from .config import GPUS_PER_NODE, AegisConfig, ModelConfig
from .staging import GB, Copy, StagePlan, hub_cache, plan_staging, served_path, split_copy

_verbose = False


def set_verbose(flag: bool) -> None:
    global _verbose
    _verbose = flag


def _vlog(*args) -> None:
    if _verbose:
        print(*args, file=sys.stderr)


def _project_root() -> Path:
    """Find the project root by searching upward for pyproject.toml."""
    anchor = Path(__file__).resolve().parent
    for directory in (anchor, *anchor.parents):
        if (directory / "pyproject.toml").exists():
            return directory
    raise FileNotFoundError(
        "Could not find project root (no pyproject.toml in any parent of "
        f"{anchor})"
    )


def _get_template_env() -> Environment:
    return Environment(
        loader=PackageLoader("aegis", "templates"),
        keep_trailing_newline=True,
    )


def _get_allocated_nodes() -> list[str]:
    """Read the list of unique nodes from PBS_NODEFILE."""
    nodefile = os.environ.get("PBS_NODEFILE")
    if not nodefile:
        print("Error: PBS_NODEFILE not set. Are you inside a PBS allocation?", file=sys.stderr)
        sys.exit(1)
    with open(nodefile) as f:
        nodes = list(dict.fromkeys(line.strip() for line in f if line.strip()))
    return nodes


def _ensure_bcast() -> Path:
    """Compile bcast if the binary is missing or the source is newer."""
    tools_dir = _project_root() / "tools"
    bcast_bin = tools_dir / "bcast"
    bcast_src = tools_dir / "bcast.c"

    needs_build = (
        not bcast_bin.exists()
        or (bcast_src.exists() and bcast_src.stat().st_mtime > bcast_bin.stat().st_mtime)
    )

    if needs_build:
        print("Compiling bcast...", file=sys.stderr)
        _vlog(f"  [bcast] make bcast (cwd={tools_dir})")
        result = subprocess.run(["make", "bcast"], cwd=tools_dir)
        if result.returncode != 0:
            print("Failed to compile bcast.", file=sys.stderr)
            sys.exit(1)

    return bcast_bin


def stage_conda_env(config: AegisConfig) -> float | None:
    """Compile bcast (if needed) and broadcast a conda-pack tarball to all nodes.

    Returns the elapsed time in seconds, or None if staging was skipped.
    """
    if not config.conda_env:
        return None

    bcast_bin = _ensure_bcast()

    tarball = config.conda_env
    print(f"Staging conda env: {tarball} -> /tmp", file=sys.stderr)

    env = os.environ.copy()
    env["MPIR_CVAR_CH4_OFI_ENABLE_MULTI_NIC_STRIPING"] = "1"
    env["MPIR_CVAR_CH4_OFI_MAX_NICS"] = "4"

    cmd = ["mpiexec", "-ppn", "1", "--cpu-bind", "numa", str(bcast_bin), tarball, "/tmp"]
    _vlog(f"  [conda-stage] {shlex.join(cmd)}")
    t0 = time.monotonic()
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print("Conda env staging failed.", file=sys.stderr)
        sys.exit(1)
    elapsed = time.monotonic() - t0
    print(f"Conda env staging complete ({elapsed:.1f}s).", file=sys.stderr)
    return elapsed


def stage_apptainer_image(config: AegisConfig) -> float | None:
    """Compile bcast (if needed) and broadcast an Apptainer image to all nodes.

    Returns the elapsed time in seconds, or None if staging was skipped.
    """
    if not config.apptainer_image:
        return None

    bcast_bin = _ensure_bcast()
    image = config.apptainer_image
    print(f"Staging apptainer image: {image} -> /tmp", file=sys.stderr)

    env = os.environ.copy()
    env["MPIR_CVAR_CH4_OFI_ENABLE_MULTI_NIC_STRIPING"] = "1"
    env["MPIR_CVAR_CH4_OFI_MAX_NICS"] = "4"

    cmd = ["mpiexec", "-ppn", "1", "--cpu-bind", "numa", str(bcast_bin), image, "/tmp"]
    _vlog(f"  [apptainer-stage] {shlex.join(cmd)}")
    t0 = time.monotonic()
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print("Apptainer image staging failed.", file=sys.stderr)
        sys.exit(1)
    elapsed = time.monotonic() - t0
    print(f"Apptainer image staging complete ({elapsed:.1f}s).", file=sys.stderr)
    return elapsed


def download_missing_weights(config: AegisConfig) -> None:
    """Download model weights from HuggingFace Hub.

    Two cases trigger a download:
    - model_source is set but the path does not yet exist on disk: weights are
      downloaded directly into model_source (a plain checkpoint directory) so
      the same config can be reused on future runs without re-downloading.
    - download_weights is True and no model_source is set: weights are
      downloaded into the {hf_home}/hub cache on this node and model_source is
      set to the resulting models--<org>--<name> tree.
    """
    needs_download = [
        m for m in config.models
        if (m.model_source and not Path(m.model_source).exists())
        or (m.download_weights and not m.model_source)
    ]
    if not needs_download:
        return

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "Error: huggingface_hub is required for weight downloading.\n"
            "Install it with: pip install huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)

    token = config.hf_token or os.environ.get("HF_TOKEN")

    for m in needs_download:
        if m.model_source and not Path(m.model_source).exists():
            print(
                f"model_source '{m.model_source}' not found. "
                f"Downloading {m.model} from HuggingFace Hub...",
                file=sys.stderr,
            )
            snapshot_download(m.model, local_dir=m.model_source, token=token)
            print(f"Downloaded {m.model} to {m.model_source}", file=sys.stderr)
        else:
            # download_weights=True, no model_source: download into the hf_home cache
            print(f"Downloading weights from HuggingFace Hub: {m.model}", file=sys.stderr)
            snapshot = snapshot_download(m.model, cache_dir=f"{config.hf_home}/hub", token=token)
            print(f"Downloaded {m.model} to {snapshot}", file=sys.stderr)
            m.model_source = str(Path(snapshot).parents[1])  # .../models--<org>--<name>


def _bcast_command(bcast_bin: Path, args: list[str]) -> tuple[list[str], dict[str, str]]:
    """mpiexec running bcast on every node of the job (one rank per node), and its environment."""
    env = os.environ.copy()
    env["MPIR_CVAR_CH4_OFI_ENABLE_MULTI_NIC_STRIPING"] = "1"
    env["MPIR_CVAR_CH4_OFI_MAX_NICS"] = "4"
    return ["mpiexec", "-ppn", "1", "--cpu-bind", "numa", str(bcast_bin), *args], env


def _bcast(bcast_bin: Path, args: list[str], label: str) -> None:
    """Broadcast to every node of the job (one rank per node), or exit."""
    cmd, env = _bcast_command(bcast_bin, args)
    _vlog(f"  [weight-stage] {shlex.join(cmd)}")
    t0 = time.monotonic()
    if subprocess.run(cmd, env=env).returncode != 0:
        print(f"Weight staging failed for {label}.", file=sys.stderr)
        sys.exit(1)
    print(f"Weight staging complete for {label} ({time.monotonic() - t0:.1f}s).", file=sys.stderr)


_STREAM_POLL = 0.5  # seconds between checks on running broadcasts
_SHOWN_LINES = 20   # of a concurrent broadcast's output, shown when it ends
# What a broadcast prints when its node's Slingshot NICs have no resources
# left for another MPI application, e.g. on Aurora with 16 at once (job 9159963).
_NICS_EXHAUSTED = "no LE pools available"
_STOP_GRACE = 30    # seconds a terminated broadcast gets to exit before it is killed


# Run on every node (mpiexec -ppn 1) once all of a plan's copies and links are
# staged, with the listed copies' dirs as JSON: each gets the mode a
# whole-tree copy would give it, the source dir's permission bits (tar, as a
# user, drops setuid, setgid and sticky) less this node's umask, as tar
# applies it. A dir that is a symlink is refused, and the mode is set through
# the open dir, so replacing the path cannot redirect it; the dir's parents
# (the stage dir and above) are trusted. The first node (rank 0) leaves a
# resident dir, the source itself, as it is, as bcast --no-root-write does.
_FINALIZE = r"""
import json, os, sys
mask = os.umask(0)
os.umask(mask)
first = os.environ.get("PALS_RANKID", os.environ.get("PMI_RANK", "0")) == "0"
failed = []
for d in json.loads(sys.argv[1]):
    if d["resident"] and first:
        continue
    try:
        fd = os.open(d["path"], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        failed.append(d["path"] + (": a symlink" if os.path.islink(d["path"]) else ": " + exc.strerror))
        continue
    try:
        os.fchmod(fd, d["mode"] & ~mask)
    finally:
        os.close(fd)
if failed:
    sys.exit(os.uname().nodename + ": cannot set the mode of " + "; ".join(failed))
"""


def _finalize_dirs(plan: StagePlan) -> None:
    """Give the listed copies' dirs their final mode on every node, or exit.

    bcast --private keeps them 0700 while they are filled: concurrent parts,
    a dir's plain and dereferenced copies and the links all write into the
    same dir, and a read-only source mode set earlier would stop them.
    """
    dirs = {copy.target: {"path": copy.target, "mode": stat.S_IMODE(os.stat(copy.source).st_mode) & 0o777,
                          "resident": copy.no_root_write}
            for copy in plan.copies if copy.entries is not None}
    if not dirs:
        return
    cmd = ["mpiexec", "-ppn", "1", sys.executable, "-I", "-c", _FINALIZE, json.dumps(list(dirs.values()))]
    _vlog(f"  [weight-stage] {shlex.join(cmd)}")
    if subprocess.run(cmd, env=os.environ.copy()).returncode != 0:
        print("Weight staging failed: could not give the staged dirs their final mode.", file=sys.stderr)
        sys.exit(1)


def _gbps(nbytes: int, seconds: float) -> str:
    """A transfer rate for the staging report."""
    return f"{nbytes / GB / seconds:.2f} GB/s" if seconds > 0 else "-- GB/s"


def _stop_broadcasts(procs: list[subprocess.Popen]) -> None:
    """Terminate the broadcasts still running, and kill any that outlive
    _STOP_GRACE, or all that are left if another interrupt cuts the wait short."""
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + _STOP_GRACE
    try:
        for proc in procs:
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
    finally:
        left = [proc for proc in procs if proc.poll() is None]
        for proc in left:  # all of them before waiting on any
            proc.kill()
        for proc in left:
            proc.wait()


def _log_lines(log: Path) -> list[str]:
    try:
        return log.read_text(errors="replace").splitlines()
    except OSError:
        return []


def _bcast_streams(bcast_bin: Path, jobs: list[tuple[Copy, str, list[str], Path]], streams: int) -> None:
    """Run the broadcasts up to `streams` at a time, one mpiexec each, or exit.

    Each broadcast is reported as it finishes, with the end of its output
    (mpiexec's, bcast's and tar's, kept in its log file), then the wall time
    and the aggregate rate. If one fails, the others are stopped (running
    ones are terminated, the rest never start) and Aegis exits naming the
    failed one, and saying so if the NICs ran out of resources.
    """
    total = sum(job[0].nbytes for job in jobs)
    width = min(streams, len(jobs))
    print(f"Staging weights: {total / GB:.1f} GB in {len(jobs)} broadcast(s), {width} at a time",
          file=sys.stderr)
    pending = list(jobs)
    running: dict[subprocess.Popen, tuple[Copy, str, Path, float]] = {}
    done = 0
    t0 = time.monotonic()
    try:
        while pending or running:
            while pending and len(running) < streams:
                copy, label, args, log = pending.pop(0)
                cmd, env = _bcast_command(bcast_bin, args)
                print(f"Staging weights: {label} ({copy.nbytes / GB:.1f} GB)", file=sys.stderr)
                _vlog(f"  [weight-stage] {shlex.join(cmd)} > {log}")
                # Concurrent mpiexec must not share one stdin (each forwards it to its rank 0).
                with open(log, "w") as out:
                    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                            stderr=subprocess.STDOUT)
                running[proc] = (copy, label, log, time.monotonic())
            finished = [proc for proc in running if proc.poll() is not None]
            if not finished:
                time.sleep(_STREAM_POLL)
                continue
            for proc in finished:
                copy, label, log, started = running.pop(proc)
                elapsed = time.monotonic() - started
                output = _log_lines(log)
                if proc.returncode == 0:
                    done += 1
                    print(f"Weight staging complete for {label} ({elapsed:.1f}s, "
                          f"{_gbps(copy.nbytes, elapsed)}; {done}/{len(jobs)} done).", file=sys.stderr)
                else:
                    print(f"Weight staging failed for {label} (exit code {proc.returncode} "
                          f"after {elapsed:.1f}s).", file=sys.stderr)
                if len(output) > _SHOWN_LINES:
                    print(f"    ... (all of it in {log})", file=sys.stderr)
                for line in output[-_SHOWN_LINES:]:
                    print(f"    {line}", file=sys.stderr)
                if proc.returncode != 0 and any(_NICS_EXHAUSTED in line for line in output):
                    print(f"  Hint: a node's Slingshot NICs had no resources left for another broadcast "
                          f"(\"{_NICS_EXHAUSTED}\"): lower stage_streams, {streams} now. On Aurora "
                          "8 works and 16 does not.", file=sys.stderr)
            if any(proc.returncode != 0 for proc in finished):
                if running or pending:
                    print(f"Stopping weight staging: terminating {len(running)} running broadcast(s); "
                          f"{len(pending)} not started.", file=sys.stderr)
                sys.exit(1)
    finally:
        _stop_broadcasts(list(running))  # on a failure, or an interrupt
    wall = time.monotonic() - t0
    print(f"Weight staging complete: {total / GB:.1f} GB in {wall:.1f}s with {width} stream(s) "
          f"({_gbps(total, wall)}).", file=sys.stderr)


def stage_weights(config: AegisConfig, plan: StagePlan | None = None) -> float | None:
    """Compile bcast (if needed) and broadcast model weights to node-local dirs.

    Runs the copies of a staging plan (see staging.plan_staging), then puts
    the symlinks for shards placed outside the primary stage dir on every
    node. With stage_streams above 1, each copy of listed entries is split
    by size into up to that many parts, and that many broadcasts run at
    once. Returns the total elapsed time in seconds, or None if staging was
    skipped.
    """
    if plan is None:
        download_missing_weights(config)
        plan = plan_staging(config)
    if not plan.copies:
        print("No model weights to stage.", file=sys.stderr)
        return None

    bcast_bin = _ensure_bcast()
    work = Path(config.endpoints_file).resolve().parent / "stage"
    work.mkdir(parents=True, exist_ok=True)
    streams = config.stage_streams

    # Split each copy of listed entries into up to `streams` parts, and take
    # the parts in turns (the first part of every copy, then the second, ...)
    # so that concurrent broadcasts spread over the copies and their target
    # dirs. With one stream these are the plan's copies, in its order.
    splits = [split_copy(copy, streams) for copy in plan.copies]
    order = [(parts[j], j + 1, len(parts))
             for j in range(max(map(len, splits))) for parts in splits if j < len(parts)]
    jobs = []
    for i, (copy, part, nparts) in enumerate(order):
        # With several streams each broadcast gets its own label, so that a
        # failure names it: a dir's plain and dereferenced copies share a target.
        label = f"{copy.source} -> {copy.target}"
        if streams > 1 and copy.dereference:
            label += ", dereferenced"
        if nparts > 1:
            label += f", part {part}/{nparts}"
        args = ["--no-root-write"] if copy.no_root_write else []
        if copy.dereference:
            args.append("--dereference")
        if copy.entries is None:
            args += [str(copy.source), str(Path(copy.target).parent)]
        else:
            listing = work / f"{i}_{copy.source.name}.list"
            # NUL-terminated (read with tar --null): a name may contain newlines.
            listing.write_bytes(b"".join(os.fsencode(e) + b"\0" for e in copy.entries))
            # The archive holds the entries, not the dir: it stays private while
            # it is filled, and gets its mode at the end (_finalize_dirs).
            args += ["--private", "--files-from", str(listing), str(copy.source), copy.target]
        jobs.append((copy, label, args, work / f"{i}_{copy.source.name}.log"))

    t_total = time.monotonic()
    if streams == 1:
        for copy, label, args, _ in jobs:
            print(f"Staging weights: {copy.source} -> {copy.target} ({copy.nbytes / GB:.1f} GB)",
                  file=sys.stderr)
            _bcast(bcast_bin, args, label)
    else:
        _bcast_streams(bcast_bin, jobs, streams)

    for served_dir, links in plan.links.items():
        # Build the symlinks once on the shared filesystem; bcast copies them as links.
        tree = work / "links" / Path(served_dir).name
        shutil.rmtree(tree, ignore_errors=True)
        # tar gives the served dir the tree's mode: private, as it is until the end.
        tree.mkdir(parents=True, mode=0o700)
        for name, shard in links.items():
            (tree / name).symlink_to(shard)
        print(f"Linking {len(links)} shard(s) into {served_dir}", file=sys.stderr)
        # A first node that holds the served dir as the source itself has every
        # shard there: links would replace them, and reset the dir's mode.
        resident = any(c.no_root_write for c in plan.copies if c.target == served_dir)
        args = ["--no-root-write"] if resident else []
        _bcast(bcast_bin, [*args, str(tree), str(Path(served_dir).parent)], f"shard links in {served_dir}")
    _finalize_dirs(plan)  # every writer is done

    total_elapsed = time.monotonic() - t_total
    print("All weight staging complete.", file=sys.stderr)
    return total_elapsed


_PROBE_TIMEOUT = 5   # seconds per /health request
_PROBE_THREADS = 32  # concurrent probes per cycle


def _probe(opener, endpoint: tuple[str, int]) -> bool:
    """True if the instance's /health answers 200."""
    node, port = endpoint
    try:
        with opener.open(f"http://{node}:{port}/health", timeout=_PROBE_TIMEOUT) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError) as exc:
        _vlog(f"  {node}:{port} not ready: {getattr(exc, 'reason', exc)}")
        return False


def _wait_for_instances(
    endpoints: list[tuple[str, int]],
    poll_interval: float = 10,
    timeout: int | list[int] = 600,
    procs: list | None = None,
    started: list[float] | None = None,
) -> list[tuple[str, int]]:
    """Poll /health on each instance until each is healthy, failed or timed out.

    timeout is in seconds: one value, or one per endpoint, counted from that
    instance's own start (started: its launch time on time.monotonic(),
    default now). Probes run concurrently and each result is settled as soon
    as it arrives; an endpoint whose probe failed is probed again
    poll_interval later, so a slow probe cannot use up another endpoint's
    time. An instance times out only when a probe fails after its deadline.
    procs holds each endpoint's mpiexec process: an instance whose process
    has exited is failed at once, and processes are checked again when an
    instance turns healthy and before returning, so a dead instance is never
    returned. Returns the endpoints that are healthy and still running.
    """
    # Bypass http_proxy env vars — health checks target internal compute nodes.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    count = len(endpoints)
    timeouts = timeout if isinstance(timeout, list) else [timeout] * count
    procs = procs if procs is not None else [None] * count
    start = time.monotonic()
    started = started if started is not None else [start] * count
    deadlines = [s + t for s, t in zip(started, timeouts)]
    next_probe = [start] * count
    ready_times: dict[tuple[str, int], float] = {}
    failed: dict[tuple[str, int], str] = {}
    inflight: dict = {}  # probe future -> endpoint index

    def exited(i: int) -> bool:
        return procs[i] is not None and procs[i].poll() is not None

    def fail_exited() -> None:
        for i, endpoint in enumerate(endpoints):
            if endpoint in failed or not exited(i):
                continue
            node, port = endpoint
            code = procs[i].returncode
            when = "after" if ready_times.pop(endpoint, None) is not None else "before"
            failed[endpoint] = f"exited (code {code}) {when} becoming healthy"
            print(f"Instance {node}:{port} exited with code {code} {when} becoming healthy",
                  file=sys.stderr)

    last_report = start
    with ThreadPoolExecutor(max_workers=max(1, min(_PROBE_THREADS, count))) as pool:
        while True:
            fail_exited()
            pending = [i for i, ep in enumerate(endpoints) if ep not in ready_times and ep not in failed]
            if not pending:
                break
            now = time.monotonic()
            busy = set(inflight.values())
            for i in pending:
                if i not in busy and now >= next_probe[i]:
                    inflight[pool.submit(_probe, opener, endpoints[i])] = i
            if not inflight:
                time.sleep(max(0.0, min(next_probe[i] for i in pending) - now))
                continue
            done, _ = futures_wait(list(inflight), timeout=poll_interval, return_when=FIRST_COMPLETED)
            now = time.monotonic()
            for future in done:
                i = inflight.pop(future)
                endpoint = endpoints[i]
                node, port = endpoint
                if endpoint in failed or endpoint in ready_times:
                    continue
                if future.result() and not exited(i):
                    ready_times[endpoint] = now - started[i]
                    print(
                        f"Instance {node}:{port} ready in {ready_times[endpoint]:.1f}s "
                        f"({len(ready_times)}/{count})",
                        file=sys.stderr,
                    )
                elif now > deadlines[i]:
                    failed[endpoint] = f"timed out after {timeouts[i]}s"
                    print(f"Instance {node}:{port} not healthy after {timeouts[i]}s", file=sys.stderr)
                else:
                    next_probe[i] = now + poll_interval
            if now - last_report >= max(poll_interval, 10):
                last_report = now
                remaining = count - len(ready_times) - len(failed)
                print(
                    f"[wait] {len(ready_times)}/{count} ready, {len(failed)} failed, "
                    f"{remaining} pending ({now - start:.0f}s elapsed)",
                    file=sys.stderr,
                )
    fail_exited()  # a process may have exited during the last probes

    if ready_times:
        print("Instance startup times:", file=sys.stderr)
        for node, port in endpoints:
            if (node, port) in ready_times:
                print(f"  {node}:{port}  {ready_times[(node, port)]:.1f}s", file=sys.stderr)
            else:
                print(f"  {node}:{port}  {failed[(node, port)]}", file=sys.stderr)
        times = list(ready_times.values())
        avg = sum(times) / len(times)
        print(f"  Average: {avg:.1f}s (min {min(times):.1f}s, max {max(times):.1f}s)", file=sys.stderr)

    return [ep for ep in endpoints if ep in ready_times]


_POPEN_MAX_RETRIES = 8
_POPEN_RETRY_BASE = 0.25  # seconds; doubles each attempt (0.25 → 32s max)


def _popen_with_retry(cmd: list[str]) -> subprocess.Popen:
    """Launch a subprocess, retrying on EAGAIN (fork limit hit at large scale)."""
    for attempt in range(_POPEN_MAX_RETRIES):
        try:
            return subprocess.Popen(cmd, env=os.environ)
        except BlockingIOError as exc:
            if exc.errno != errno.EAGAIN or attempt == _POPEN_MAX_RETRIES - 1:
                raise
            wait = _POPEN_RETRY_BASE * (2 ** attempt)
            print(
                f"  [mpiexec] fork limit hit (EAGAIN), retry {attempt + 1}/"
                f"{_POPEN_MAX_RETRIES - 1} in {wait:.2f}s …",
                file=sys.stderr,
            )
            time.sleep(wait)
    raise RuntimeError("unreachable")  # pragma: no cover


@dataclass
class Instance:
    """Placement of one vLLM instance."""
    model: ModelConfig
    index: int                       # instance number within its model
    nodes: list[str]                 # nodes[0] runs the API server
    port: int
    ze_affinity_mask: str | None     # tile slice; None for multi-node instances


def plan_instances(config: AegisConfig, nodes: list[str]) -> list[Instance]:
    """Assign every instance its nodes, port and tile slice.

    Instances smaller than a node are packed instances_per_node to a node,
    each on its own slice of tiles_per_instance tiles and its own port.
    Instances of k whole nodes get k consecutive nodes. Each model starts
    on a fresh node.
    """
    plan = []
    node_offset = 0
    for m in config.models:
        tiles, npi, iph = m.tiles_per_instance, m.nodes_per_instance, m.instances_per_node
        for j in range(m.instances):
            if npi > 1:
                start = node_offset + j * npi
                plan.append(Instance(m, j, nodes[start:start + npi], config.port_start, None))
            else:
                slot = j % iph
                mask = ",".join(str(t) for t in range(slot * tiles, (slot + 1) * tiles))
                node = nodes[node_offset + j // iph]
                plan.append(Instance(m, j, [node], config.port_start + slot, mask))
        node_offset += m.nodes_needed
    return plan


def _vllm_args(items: list) -> list[str]:
    """extra_vllm_args as shell-quoted words for the instance script.

    Each item is one argument (numbers are converted), so a JSON value stays
    whole. An option item that contains spaces (e.g. "--max-model-len 4096")
    is split shell-style, as the template's unquoted rendering used to do.
    """
    words = []
    for item in map(str, items):
        if item.startswith("-") and any(c.isspace() for c in item):
            words.extend(shlex.split(item))
        else:
            words.append(item)
    return [shlex.quote(w) for w in words]


def _model_template_vars(config: AegisConfig, m: ModelConfig) -> dict:
    """Template variables a model's instance and preflight scripts share.

    Values that land in shell words (model name, served path, hub cache,
    dtype, apptainer image, conda archive, extra args, env values) are
    shell-quoted here; hf_home is escaped for the double quotes it sits in.
    """
    path, cache = served_path(m, config.stage_dirs), hub_cache(m)
    return dict(
        model=shlex.quote(m.model),
        tensor_parallel_size=m.tensor_parallel_size,
        pipeline_parallel_size=m.pipeline_parallel_size,
        hf_home=re.sub(r'([\\"$`])', r"\\\1", config.hf_home),  # inside double quotes
        extra_vllm_args=_vllm_args(m.extra_vllm_args),
        env={k: shlex.quote(v) for k, v in m.env.items()},
        dtype=shlex.quote(m.dtype) if m.dtype else None,
        enforce_eager=m.enforce_eager,
        trust_remote_code=m.trust_remote_code,
        numa=m.numa,
        prewarm=m.prewarm,
        conda_env=config.conda_env,
        conda_archive=shlex.quote(f"/tmp/{Path(config.conda_env).name}") if config.conda_env else None,
        frameworks_module=config.frameworks_module,
        apptainer_image=config.apptainer_image,
        apptainer_path=shlex.quote(f"/tmp/{Path(config.apptainer_image).name}") if config.apptainer_image else None,
        hf_hub_offline=bool(m.model_source),
        serve_path=shlex.quote(path) if path else None,
        hub_cache=shlex.quote(cache) if cache else None,
        modelinfo_cache_script=str(_project_root() / "tools" / "vllm_build_all_modelinfo_caches.py"),
    )


PREFLIGHT_TIMEOUT = 900  # seconds


def preflight_env(config: AegisConfig) -> None:
    """Check each model's environment on one node, before the weights are staged.

    Renders preflight.sh.j2 (the instance script's environment followed by
    the checks) and runs it with mpiexec on the first node: it records the
    module list and /opt/aurora contents, imports torch and vLLM, registers
    vLLM's plugins as vLLM does, and counts the XPU tiles. Script and log
    stay in the run directory. Exits with the log's tail when a check fails.
    """
    node = _get_allocated_nodes()[0]
    run_dir = Path(config.endpoints_file).resolve().parent
    run_dir.mkdir(parents=True, exist_ok=True)
    template = _get_template_env().get_template("preflight.sh.j2")
    for m in config.models:
        if m.nodes_per_instance > 1:
            tiles = GPUS_PER_NODE
        else:
            tiles = min(m.instances, m.instances_per_node) * m.tiles_per_instance
        script = run_dir / f"preflight_{m.model.replace('/', '_')}.sh"
        variables = {**_model_template_vars(config, m), "prewarm": []}
        script.write_text(template.render(**variables, port=config.port_start, preflight_tiles=tiles))
        script.chmod(0o755)
        log = script.with_suffix(".log")
        cmd = ["mpiexec", "-n", "1", "--host", node, str(script)]
        print(f"Preflight for {m.model} on {node} (log: {log})", file=sys.stderr)
        _vlog(f"  [preflight] {shlex.join(cmd)}")
        t0 = time.monotonic()
        with open(log, "w") as out:
            try:
                rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT,
                                    timeout=PREFLIGHT_TIMEOUT).returncode
            except subprocess.TimeoutExpired:
                rc = None
        lines = log.read_text().splitlines()
        if rc != 0:
            reason = f"timed out after {PREFLIGHT_TIMEOUT}s" if rc is None else f"failed (exit code {rc})"
            print(f"Error: preflight for {m.model} {reason}. Last lines of {log}:", file=sys.stderr)
            for line in lines[-25:]:
                print(f"  {line}", file=sys.stderr)
            sys.exit(1)
        versions = next((line for line in reversed(lines) if line.startswith("python ")), "")
        print(f"Preflight passed for {m.model} in {time.monotonic() - t0:.0f}s: {versions}",
              file=sys.stderr)


def _start_heartbeat(config: AegisConfig, endpoints: list[tuple[str, int]],
                     endpoint_models: dict[tuple[str, int], str], log) -> subprocess.Popen:
    """Start the heartbeat/registry process for these endpoints."""
    args = [sys.executable, "-m", "aegis.heartbeat", "--registry-port", str(config.registry_port)]
    for node, port in endpoints:
        args.append(f"vllm-{node}-{port}:{node}:{port}:{endpoint_models[(node, port)]}")
    _vlog(f"  [heartbeat] {shlex.join(args)}")
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log)


def _master_port(config: AegisConfig) -> int:
    """torch.distributed port on node 0 of multi-node instances.

    The first port above the API ports Aegis can assign on a node
    (port_start .. port_start+11), skipping the registry port.
    """
    port = config.port_start + GPUS_PER_NODE
    return port + 1 if port == config.registry_port else port


def launch_instances(
    config: AegisConfig,
    staging_times: dict[str, float] | None = None,
) -> None:
    """Launch vLLM instances across allocated nodes."""
    nodes = _get_allocated_nodes()
    total_nodes_needed = config.nodes_needed

    if len(nodes) < total_nodes_needed:
        print(
            f"Error: Need {total_nodes_needed} nodes but only {len(nodes)} allocated.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Scripts and logs go into the run directory (the endpoints file's, which
    # embeds the run id, e.g. local_runs/20250328_192000/) on the shared
    # filesystem, so they outlive the job, and are kept for debugging.
    run_dir = Path(config.endpoints_file).resolve().parent
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    template = _get_template_env().get_template("instance.sh.j2")

    endpoints = []
    endpoint_models: dict[tuple[str, int], str] = {}
    procs = []
    started = []  # each instance's launch time, for its own startup deadline
    timeouts = []
    master_port = _master_port(config)

    for instance_idx, inst in enumerate(plan_instances(config, nodes)):
        model_cfg, j, port = inst.model, inst.index, inst.port
        ze_affinity_mask = inst.ze_affinity_mask
        instance_nodes = inst.nodes

        # Each instance gets its own script (unique port + affinity mask)
        script_content = template.render(
            **_model_template_vars(config, model_cfg),
            port=port,
            nnodes=len(instance_nodes),
            group_hosts=[n.split(".")[0] for n in instance_nodes],
            master_port=master_port,
            ze_affinity_mask=ze_affinity_mask,
        )
        script_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".sh",
            prefix=f"aegis_{model_cfg.model.replace('/', '_')}_i{j}_",
            dir=run_dir, delete=False,
        )
        script_file.write(script_content)
        script_file.close()
        os.chmod(script_file.name, 0o755)

        head_node = instance_nodes[0]
        endpoints.append((head_node, port))
        endpoint_models[(head_node, port)] = model_cfg.model
        timeouts.append(model_cfg.startup_timeout or config.startup_timeout)

        af_msg = f" ZE_AFFINITY_MASK={ze_affinity_mask}" if ze_affinity_mask else ""
        _vlog(f"  [instance {instance_idx}] {model_cfg.model} "
              f"node={head_node} port={port}{af_msg}")

        # Launch via mpiexec — one invocation per instance. A multi-node
        # instance is one mpiexec over its nodes, so if any node's rank fails
        # mpiexec (--abort-on-failure, the default) stops the whole instance.
        # Each node writes the instance's output to <script>.<host>.out/.err.
        log = f"{log_dir}/{Path(script_file.name).stem}.%h"
        if len(instance_nodes) > 1:
            mpi_cmd = [
                "mpiexec", "-n", str(len(instance_nodes)), "--ppn", "1",
                "--hosts", ",".join(instance_nodes),
                "-o", f"{log}.out", "-e", f"{log}.err",
                script_file.name,
            ]
        else:
            mpi_cmd = [
                "mpiexec", "-n", "1",
                "--host", head_node,
                "-o", f"{log}.out", "-e", f"{log}.err",
                script_file.name,
            ]
        if model_cfg.numa == "none":
            # mpiexec binds each rank to one hardware thread by default; with
            # numa: socket0 the script's numactl widens that to socket 0.
            mpi_cmd[1:1] = ["--cpu-bind", "none"]

        _vlog(f"  [mpiexec] {shlex.join(mpi_cmd)}")
        procs.append(_popen_with_retry(mpi_cmd))
        started.append(time.monotonic())

    total_instances = len(endpoints)
    t_wait_start = time.monotonic()
    print(f"Launched {total_instances} instance(s), waiting for health checks...", file=sys.stderr)

    # Spawn the heartbeat process which creates the in-memory registry,
    # registers all instances as STARTING, and serves the HTTP query API.
    head_node = nodes[0]
    heartbeat_log = open(log_dir / "heartbeat.log", "w")
    heartbeat = _start_heartbeat(config, endpoints, endpoint_models, heartbeat_log)
    print(
        f"Heartbeat monitor started. Registry: http://{head_node}:{config.registry_port}  Logs: {log_dir}",
        file=sys.stderr,
    )

    # Write the registry URL sidecar file early so the submit side can find it
    # as soon as the registry is available, even before instances are healthy.
    registry_url = f"http://{head_node}:{config.registry_port}"
    registry_file = Path(config.endpoints_file).parent / "aegis_registry_url.txt"
    with open(registry_file, "w") as f:
        f.write(registry_url + "\n")

    healthy = _wait_for_instances(endpoints, timeout=timeouts, procs=procs, started=started)

    if not healthy:
        # Fail fast: stop what was started so the job (or allocation) is freed
        # instead of idling until walltime. Scripts and logs stay in run_dir.
        for proc in [*procs, heartbeat]:
            if proc.poll() is None:
                proc.terminate()
        print(
            f"Error: No instances became healthy. Instance scripts: {run_dir}  Logs: {log_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Stop the instances that did not come up (timed out, or exited): a late
    # one would serve outside the endpoints file, and the heartbeat would
    # register it. The heartbeat restarts with the healthy instances only.
    unhealthy = [(ep, proc) for ep, proc in zip(endpoints, procs) if ep not in healthy]
    if unhealthy:
        for _, proc in unhealthy:
            if proc.poll() is None:
                proc.terminate()
        print(
            f"Stopped {len(unhealthy)} instance(s) that did not become healthy: "
            + ", ".join(f"{n}:{p}" for (n, p), _ in unhealthy),
            file=sys.stderr,
        )
        heartbeat.terminate()
        heartbeat.wait(timeout=30)
        heartbeat = _start_heartbeat(config, healthy, endpoint_models, heartbeat_log)

    # The heartbeat loop will naturally transition instances from STARTING to
    # HEALTHY once their /health endpoints respond 200 — no separate update needed.

    # Write an endpoints file with only the healthy instances.
    endpoints_file = Path(config.endpoints_file)
    with open(endpoints_file, "w") as f:
        for node, port in healthy:
            f.write(f"{node}:{port}\n")

    # Update the 'latest' symlinks in the parent local_runs/ directory so that
    # configs pointing to local_runs/aegis_endpoints.txt always resolve to the
    # most recently completed run without needing any path changes.
    # A failure here must not end the job (its instances are healthy), e.g.
    # when two runs in one local_runs/ update the links at the same moment.
    _run_dir = endpoints_file.parent
    _local_runs = _run_dir.parent
    if _local_runs.name == "local_runs":
        for _fname in ("aegis_endpoints.txt", "aegis_registry_url.txt"):
            if (_run_dir / _fname).exists():
                _link = _local_runs / _fname
                try:
                    _link.unlink(missing_ok=True)
                    _link.symlink_to(Path(_run_dir.name) / _fname)
                except OSError as exc:
                    print(f"Warning: could not update {_link}: {exc}", file=sys.stderr)

    total_wait = time.monotonic() - t_wait_start
    total_staging = sum(staging_times.values()) if staging_times else 0.0

    if staging_times:
        print("Staging times:", file=sys.stderr)
        labels = {"conda_env": "conda env", "apptainer_image": "apptainer image", "weights": "weights"}
        for key, label in labels.items():
            t = staging_times.get(key)
            if t is not None:
                print(f"  {label + ':':<20} {t:.1f}s", file=sys.stderr)
        print(f"  {'total:':<20} {total_staging:.1f}s", file=sys.stderr)

    print(
        f"{len(healthy)}/{total_instances} instance(s) are healthy "
        f"(total wait: {total_wait + total_staging:.1f}s).",
        file=sys.stderr,
    )
    print(f"Endpoints written to {endpoints_file.resolve()}", file=sys.stderr)
