"""Shared helpers: run the launcher with PBS, mpiexec and health checks mocked."""
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def fake_nodes(n: int) -> list[str]:
    """Aurora-style PBS_NODEFILE entries (FQDNs)."""
    return [f"x1000c0s{i}b0n0.hostmgmt1000.cm.aurora.alcf.anl.gov" for i in range(n)]


def run_launch(config, nodes: list[str], tmp_path: Path, monkeypatch) -> dict:
    """Run launch_instances() without PBS, mpiexec or vLLM.

    Returns the mpiexec commands, the instance scripts they would run (read
    at launch time), and the endpoints file the launcher wrote.
    """
    from aegis import launcher

    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    config.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
    launched: list[dict] = []

    def fake_popen(cmd):
        launched.append({"cmd": list(cmd), "script": Path(cmd[-1]).read_text()})
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    with patch.object(launcher, "_get_allocated_nodes", return_value=list(nodes)), \
         patch.object(launcher, "_popen_with_retry", side_effect=fake_popen), \
         patch.object(launcher.subprocess, "Popen") as heartbeat, \
         patch.object(launcher, "_wait_for_instances",
                      side_effect=lambda endpoints, *a, **k: list(endpoints)):
        launcher.launch_instances(config)

    return {
        "launched": launched,
        "endpoints": Path(config.endpoints_file).read_text().splitlines(),
        "heartbeat": list(heartbeat.call_args.args[0]),
    }


_STUBS = {
    # Record the argv and environment vllm would start with.
    "vllm": 'printf "%s\\0" "$@" > "$STUB_OUT/vllm.argv"; env > "$STUB_OUT/vllm.env"',
    # Drop numactl's options and run the command it wraps.
    "numactl": 'while [[ "$1" == --* ]]; do shift; done; exec "$@"',
    # `apptainer exec IMAGE CMD...`: record the image, run CMD.
    "apptainer": 'printf "%s\\0" "$@" > "$STUB_OUT/apptainer.argv"; shift 2; exec "$@"',
    "module": 'echo "module $*" >> "$STUB_OUT/module.log"',
    "hostname": 'echo "$STUB_HOSTNAME"',
    "getent": 'echo "10.0.0.${2:8:1}  $2"',  # fake_nodes(i) -> 10.0.0.i
}


def run_with_stubs(script: str, tmp_path: Path, hostname: str = "x1000c0s0b0n0") -> dict:
    """Run a rendered instance script with vllm, numactl, module, hostname
    and getent stubbed out; return vllm's argv and environment."""
    import subprocess

    stubs = tmp_path / "stubs"
    out = tmp_path / "out"
    stubs.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    for name, body in _STUBS.items():
        (stubs / name).write_text(f"#!/bin/bash\n{body}\n")
        (stubs / name).chmod(0o755)
    path = tmp_path / "instance.sh"
    path.write_text(script)
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path),
           "STUB_OUT": str(out), "STUB_HOSTNAME": hostname}
    # Non-login shell, so the real `module` function is not defined.
    proc = subprocess.run(["bash", str(path)], env=env, capture_output=True, text=True, timeout=60)
    apptainer_file = out / "apptainer.argv"
    apptainer = apptainer_file.read_text().split("\0")[:-1] if apptainer_file.exists() else None
    argv_file = out / "vllm.argv"
    argv = argv_file.read_text().split("\0")[:-1] if argv_file.exists() else None
    env_file = out / "vllm.env"
    vllm_env = dict(l.split("=", 1) for l in env_file.read_text().splitlines() if "=" in l) if env_file.exists() else None
    return {"returncode": proc.returncode, "stderr": proc.stderr, "argv": argv, "env": vllm_env,
            "apptainer": apptainer}
