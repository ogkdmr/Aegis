"""Core orchestration: stage weights, launch vLLM instances."""

import errno
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, PackageLoader

from .config import GPUS_PER_NODE, AegisConfig, ModelConfig
from .staging import GB, StagePlan, hub_cache, plan_staging, served_path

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


def _bcast(bcast_bin: Path, args: list[str], label: str) -> None:
    """Broadcast to every node of the job (one rank per node), or exit."""
    env = os.environ.copy()
    env["MPIR_CVAR_CH4_OFI_ENABLE_MULTI_NIC_STRIPING"] = "1"
    env["MPIR_CVAR_CH4_OFI_MAX_NICS"] = "4"
    cmd = ["mpiexec", "-ppn", "1", "--cpu-bind", "numa", str(bcast_bin), *args]
    _vlog(f"  [weight-stage] {shlex.join(cmd)}")
    t0 = time.monotonic()
    if subprocess.run(cmd, env=env).returncode != 0:
        print(f"Weight staging failed for {label}.", file=sys.stderr)
        sys.exit(1)
    print(f"Weight staging complete for {label} ({time.monotonic() - t0:.1f}s).", file=sys.stderr)


def stage_weights(config: AegisConfig, plan: StagePlan | None = None) -> float | None:
    """Compile bcast (if needed) and broadcast model weights to node-local dirs.

    Runs the copies of a staging plan (see staging.plan_staging), then puts
    the symlinks for shards placed outside the primary stage dir on every
    node. Returns the total elapsed time in seconds, or None if staging was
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

    t_total = time.monotonic()
    for i, copy in enumerate(plan.copies):
        args = ["--no-root-write"] if copy.no_root_write else []
        if copy.entries is None:
            args += [str(copy.source), str(Path(copy.target).parent)]
        else:
            listing = work / f"{i}_{copy.source.name}.list"
            listing.write_text("".join(f"{e}\n" for e in copy.entries))
            args += ["--files-from", str(listing), str(copy.source), copy.target]
        print(f"Staging weights: {copy.source} -> {copy.target} ({copy.nbytes / GB:.1f} GB)",
              file=sys.stderr)
        _bcast(bcast_bin, args, f"{copy.source} -> {copy.target}")

    for served_dir, links in plan.links.items():
        # Build the symlinks once on the shared filesystem; bcast copies them as links.
        tree = work / "links" / Path(served_dir).name
        shutil.rmtree(tree, ignore_errors=True)
        tree.mkdir(parents=True)
        for name, shard in links.items():
            (tree / name).symlink_to(shard)
        print(f"Linking {len(links)} shard(s) into {served_dir}", file=sys.stderr)
        _bcast(bcast_bin, [str(tree), str(Path(served_dir).parent)], f"shard links in {served_dir}")

    total_elapsed = time.monotonic() - t_total
    print("All weight staging complete.", file=sys.stderr)
    return total_elapsed


def _wait_for_instances(
    endpoints: list[tuple[str, int]],
    poll_interval: int = 10,
    timeout: int = 600,
) -> list[tuple[str, int]]:
    """Poll /health on each instance until all respond 200 or timeout expires.

    Returns the list of endpoints that became healthy within the timeout.
    """
    # Bypass http_proxy env vars — health checks target internal compute nodes.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ready = set()
    ready_times: dict[tuple[str, int], float] = {}
    start = time.monotonic()
    deadline = start + timeout
    cycle = 0

    while time.monotonic() < deadline:
        cycle += 1
        newly_ready = []
        for node, port in endpoints:
            if (node, port) in ready:
                continue
            url = f"http://{node}:{port}/health"
            try:
                with opener.open(url, timeout=5) as resp:
                    if resp.status == 200:
                        elapsed = time.monotonic() - start
                        ready.add((node, port))
                        ready_times[(node, port)] = elapsed
                        newly_ready.append((node, port, elapsed))
            except (urllib.error.URLError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                _vlog(f"  [poll {cycle}] {node}:{port} not ready: {reason}")

        for node, port, elapsed in newly_ready:
            print(
                f"Instance {node}:{port} ready in {elapsed:.1f}s "
                f"({len(ready)}/{len(endpoints)})",
                file=sys.stderr,
            )

        if len(ready) == len(endpoints):
            break

        pending = len(endpoints) - len(ready)
        elapsed_total = time.monotonic() - start
        print(
            f"[poll {cycle}] {len(ready)}/{len(endpoints)} ready, "
            f"{pending} pending ({elapsed_total:.0f}s elapsed)",
            file=sys.stderr,
        )
        time.sleep(poll_interval)

    not_ready = [(n, p) for n, p in endpoints if (n, p) not in ready]
    if not_ready:
        print(
            f"Warning: Timed out after {timeout}s waiting for instances: "
            + ", ".join(f"{n}:{p}" for n, p in not_ready),
            file=sys.stderr,
        )

    if ready_times:
        print("Instance startup times:", file=sys.stderr)
        for node, port in endpoints:
            if (node, port) in ready_times:
                print(f"  {node}:{port}  {ready_times[(node, port)]:.1f}s", file=sys.stderr)
            else:
                print(f"  {node}:{port}  timed out", file=sys.stderr)
        times = list(ready_times.values())
        avg = sum(times) / len(times)
        print(f"  Average: {avg:.1f}s (min {min(times):.1f}s, max {max(times):.1f}s)", file=sys.stderr)

    return [(n, p) for n, p in endpoints if (n, p) in ready]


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

    # Create a log directory on the launch node under $TMPDIR.
    log_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "aegis-logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Write temp files into the same run directory as the endpoints file so all
    # per-run artifacts are co-located. endpoints_file is an absolute path that
    # already embeds the timestamped run_id (e.g. local_runs/20250328_192000/).
    shared_tmpdir = str(Path(config.endpoints_file).resolve().parent)
    os.makedirs(shared_tmpdir, exist_ok=True)

    env = _get_template_env()
    template = env.get_template("instance.sh.j2")

    endpoints = []
    endpoint_models: dict[tuple[str, int], str] = {}
    tmp_files = []
    instance_idx = 0
    master_port = _master_port(config)

    for inst in plan_instances(config, nodes):
        model_cfg, j, port = inst.model, inst.index, inst.port
        ze_affinity_mask = inst.ze_affinity_mask
        instance_nodes = inst.nodes

        # Each instance gets its own script (unique port + affinity mask)
        script_content = template.render(
            model=model_cfg.model,
            tensor_parallel_size=model_cfg.tensor_parallel_size,
            pipeline_parallel_size=model_cfg.pipeline_parallel_size,
            port=port,
            hf_home=config.hf_home,
            extra_vllm_args=[shlex.quote(a) for a in model_cfg.extra_vllm_args],
            env={k: shlex.quote(v) for k, v in model_cfg.env.items()},
            dtype=model_cfg.dtype,
            enforce_eager=model_cfg.enforce_eager,
            trust_remote_code=model_cfg.trust_remote_code,
            numa=model_cfg.numa,
            prewarm=model_cfg.prewarm,
            conda_env=config.conda_env,
            frameworks_module=config.frameworks_module,
            apptainer_image=config.apptainer_image,
            hf_hub_offline=bool(model_cfg.model_source),
            serve_path=served_path(model_cfg, config.stage_dirs),
            hub_cache=hub_cache(model_cfg),
            nnodes=len(instance_nodes),
            group_hosts=[n.split(".")[0] for n in instance_nodes],
            master_port=master_port,
            ze_affinity_mask=ze_affinity_mask,
            modelinfo_cache_script=str(
                _project_root() / "tools" / "vllm_build_all_modelinfo_caches.py"
            ),
        )
        script_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".sh",
            prefix=f"aegis_{model_cfg.model.replace('/', '_')}_i{j}_",
            dir=shared_tmpdir, delete=False,
        )
        script_file.write(script_content)
        script_file.close()
        os.chmod(script_file.name, 0o755)
        tmp_files.append(script_file.name)

        head_node = instance_nodes[0]
        endpoints.append((head_node, port))
        endpoint_models[(head_node, port)] = model_cfg.model

        af_msg = f" ZE_AFFINITY_MASK={ze_affinity_mask}" if ze_affinity_mask else ""
        _vlog(f"  [instance {instance_idx}] {model_cfg.model} "
              f"node={head_node} port={port}{af_msg}")

        # Launch via mpiexec — one invocation per instance. A multi-node
        # instance is one mpiexec over its nodes, so if any node's rank fails
        # mpiexec (--abort-on-failure, the default) stops the whole instance.
        if len(instance_nodes) > 1:
            mpi_cmd = [
                "mpiexec", "-n", str(len(instance_nodes)), "--ppn", "1",
                "--hosts", ",".join(instance_nodes),
                "-o", f"{log_dir}/%r/%h/out.%R",
                script_file.name,
            ]
        else:
            mpi_cmd = [
                "mpiexec", "-n", "1",
                "--host", head_node,
                "-o", f"{log_dir}/%r/%h/out.%R",
                script_file.name,
            ]
        if model_cfg.numa == "none":
            # mpiexec binds each rank to one hardware thread by default; with
            # numa: socket0 the script's numactl widens that to socket 0.
            mpi_cmd[1:1] = ["--cpu-bind", "none"]

        _vlog(f"  [mpiexec] {shlex.join(mpi_cmd)}")
        _popen_with_retry(mpi_cmd)

        instance_idx += 1

    total_instances = instance_idx
    t_wait_start = time.monotonic()
    print(f"Launched {total_instances} instance(s), waiting for health checks...", file=sys.stderr)

    # Spawn the heartbeat process which creates the in-memory registry,
    # registers all instances as STARTING, and serves the HTTP query API.
    head_node = nodes[0]
    heartbeat_args = [
        sys.executable, "-m", "aegis.heartbeat",
        "--registry-port", str(config.registry_port),
    ]
    for node, port in endpoints:
        model = endpoint_models[(node, port)]
        heartbeat_args.append(f"vllm-{node}-{port}:{node}:{port}:{model}")

    heartbeat_log = open(log_dir / "heartbeat.log", "w")
    _vlog(f"  [heartbeat] {shlex.join(heartbeat_args)}")
    subprocess.Popen(
        heartbeat_args,
        stdin=subprocess.DEVNULL,
        stdout=heartbeat_log,
        stderr=heartbeat_log,
    )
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

    healthy = _wait_for_instances(endpoints, timeout=config.startup_timeout)

    for path in tmp_files:
        os.unlink(path)

    if not healthy:
        print("Error: No instances became healthy.", file=sys.stderr)
        sys.exit(1)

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
    _run_dir = endpoints_file.parent
    _local_runs = _run_dir.parent
    if _local_runs.name == "local_runs":
        for _fname in ("aegis_endpoints.txt", "aegis_registry_url.txt"):
            if (_run_dir / _fname).exists():
                _link = _local_runs / _fname
                _link.unlink(missing_ok=True)
                _link.symlink_to(Path(_run_dir.name) / _fname)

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
