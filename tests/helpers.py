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
         patch.object(launcher.subprocess, "Popen"), \
         patch.object(launcher, "_wait_for_instances",
                      side_effect=lambda endpoints, *a, **k: list(endpoints)):
        launcher.launch_instances(config)

    return {
        "launched": launched,
        "endpoints": Path(config.endpoints_file).read_text().splitlines(),
    }
