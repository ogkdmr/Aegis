"""Fail fast, keep the evidence, and check the environment first (ExaForge #14)."""
import shutil
import subprocess
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aegis import launcher
from aegis.config import AegisConfig, ModelConfig
from aegis.scheduler import generate_pbs_script

from tests.helpers import fake_nodes, run_with_stubs

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
NODE = fake_nodes(1)[0]


def _proc(returncode=None):
    proc = MagicMock()
    proc.poll.return_value = returncode
    proc.returncode = returncode
    return proc


class _Clock:
    """time.monotonic() that advances by `step` seconds per call."""
    def __init__(self, step=1.0):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def _health(ok: set):
    """An opener whose /health answers 200 only for the ports in ok."""
    def open_(url, timeout):
        port = int(url.split(":")[-1].split("/")[0])
        if port not in ok:
            raise urllib.error.URLError("connection refused")
        resp = MagicMock(status=200)
        resp.__enter__.return_value = resp
        return resp
    opener = MagicMock()
    opener.open.side_effect = open_
    return opener


def _wait(endpoints, ok, **kw):
    with patch.object(launcher.urllib.request, "build_opener", return_value=_health(ok)), \
         patch.object(launcher.time, "sleep") as sleep, \
         patch.object(launcher.time, "monotonic", _Clock()):
        healthy = launcher._wait_for_instances(endpoints, **kw)
    return healthy, sleep.call_count


def test_exited_instance_fails_without_waiting_for_the_timeout():
    healthy, sleeps = _wait([(NODE, 8000)], ok=set(), timeout=600, procs=[_proc(1)])
    assert healthy == [] and sleeps == 0


def test_exit_of_one_instance_does_not_stop_the_others():
    eps = [(NODE, 8000), (NODE, 8001)]
    healthy, _ = _wait(eps, ok={8001}, timeout=600, procs=[_proc(0), _proc(None)])
    assert healthy == [(NODE, 8001)]


def test_per_instance_timeouts():
    eps = [(NODE, 8000), (NODE, 8001)]
    clock_ok = {8001}
    healthy, sleeps = _wait(eps, ok=clock_ok, timeout=[5, 1800], procs=[_proc(None), _proc(None)])
    assert healthy == [(NODE, 8001)]


def test_timeout_still_applies_without_procs():
    # Probes at t=0, 10, 20, 30 and 40 s; the instance times out after the
    # probe at 40 s, the first one past its 30 s deadline.
    clock = {"now": 0.0}
    with patch.object(launcher.urllib.request, "build_opener", return_value=_health(set())), \
         patch.object(launcher.time, "sleep", side_effect=lambda s: clock.update(now=clock["now"] + s)) as sleep, \
         patch.object(launcher.time, "monotonic", lambda: clock["now"]):
        healthy = launcher._wait_for_instances([(NODE, 8000)], poll_interval=10, timeout=30)
    assert healthy == [] and sleep.call_count == 4


def _launch_nothing_healthy(tmp_path, monkeypatch, cfg):
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    cfg.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
    procs, cmds = [], []

    def popen(cmd):
        cmds.append(cmd)
        procs.append(_proc(None))
        return procs[-1]

    heartbeat = _proc(None)
    with patch.object(launcher, "_get_allocated_nodes", return_value=fake_nodes(1)), \
         patch.object(launcher, "_popen_with_retry", side_effect=popen), \
         patch.object(launcher.subprocess, "Popen", return_value=heartbeat), \
         patch.object(launcher, "_wait_for_instances", return_value=[]):
        with pytest.raises(SystemExit) as exit_:
            launcher.launch_instances(cfg)
    return exit_.value.code, procs, heartbeat, cmds


def test_no_healthy_instance_exits_and_stops_everything(tmp_path, monkeypatch):
    cfg = AegisConfig(models=[ModelConfig(model="m", instances=2, tensor_parallel_size=4)])
    code, procs, heartbeat, _ = _launch_nothing_healthy(tmp_path, monkeypatch, cfg)
    assert code == 1
    assert all(p.terminate.called for p in procs) and heartbeat.terminate.called


def test_scripts_and_logs_are_kept_in_the_run_dir(tmp_path, monkeypatch):
    cfg = AegisConfig(models=[ModelConfig(model="org/m", instances=2, tensor_parallel_size=4)])
    _, _, _, cmds = _launch_nothing_healthy(tmp_path, monkeypatch, cfg)
    run = tmp_path / "run"
    scripts = sorted(run.glob("aegis_org_m_i*.sh"))
    assert len(scripts) == 2  # not deleted after the wait
    for cmd, script in zip(cmds, scripts):
        stem = f"{run}/logs/{Path(cmd[-1]).stem}.%h"
        assert cmd[cmd.index("-o") + 1] == f"{stem}.out"
        assert cmd[cmd.index("-e") + 1] == f"{stem}.err"
    assert (run / "logs" / "heartbeat.log").exists()


def test_per_model_startup_timeout_reaches_the_wait(tmp_path, monkeypatch):
    cfg = AegisConfig(startup_timeout=600, models=[
        ModelConfig(model="slow", tensor_parallel_size=12, startup_timeout=1800),
        ModelConfig(model="fast", tensor_parallel_size=12),
    ])
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    cfg.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
    with patch.object(launcher, "_get_allocated_nodes", return_value=fake_nodes(2)), \
         patch.object(launcher, "_popen_with_retry", return_value=_proc(None)), \
         patch.object(launcher.subprocess, "Popen"), \
         patch.object(launcher, "_wait_for_instances", return_value=[(fake_nodes(2)[0], 8000)]) as wait:
        launcher.launch_instances(cfg)
    assert wait.call_args.kwargs["timeout"] == [1800, 600]


def test_pbs_job_exits_when_launch_fails():
    script = generate_pbs_script(AegisConfig(account="A", models=[ModelConfig(model="m")]), run_dir="/run")
    assert "aegis launch --config /run/.aegis_config.yaml || exit 1\n" in script


# -- one-node environment preflight -------------------------------------------

MODULE = "frameworks/2026.1.0"


def _preflight(tmp_path, cfg, rc=0, output="python 3.12.12  torch 2.13  vllm 0.26.1  XPU tiles 12\n"):
    cfg.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
    calls = []

    def run(cmd, stdout, stderr, timeout):
        calls.append(cmd)
        stdout.write(output)
        if rc is None:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return MagicMock(returncode=rc)

    with patch.object(launcher, "_get_allocated_nodes", return_value=fake_nodes(2)), \
         patch.object(launcher.subprocess, "run", side_effect=run):
        launcher.preflight_env(cfg)
    return calls


def _ergo_cfg():
    return AegisConfig(frameworks_module=MODULE, models=[ModelConfig(
        model="ergo", tensor_parallel_size=4, pipeline_parallel_size=3,
        env={"PYTHONPATH": "/home/user/ergo/plugin"})])


def test_preflight_runs_on_one_node_and_keeps_script_and_log(tmp_path):
    (cmd,) = _preflight(tmp_path, _ergo_cfg())
    assert cmd[:5] == ["mpiexec", "-n", "1", "--host", fake_nodes(2)[0]]
    script = Path(cmd[-1])
    assert script.parent == tmp_path / "run" and script.with_suffix(".log").exists()
    text = script.read_text()
    assert f"module load {MODULE}" in text and "export PYTHONPATH=/home/user/ergo/plugin" in text
    assert "ls -l /opt/aurora" in text and "module -t list" in text
    assert "torch.xpu.device_count()" in text and "if tiles < 12:" in text
    assert "vllm serve" not in text and "load_harmony_encoding" not in text


@pytest.mark.parametrize("rc,reason", [(3, "failed (exit code 3)"), (None, "timed out")])
def test_preflight_failure_aborts_with_the_log_tail(tmp_path, capsys, rc, reason):
    with pytest.raises(SystemExit) as exit_:
        _preflight(tmp_path, _ergo_cfg(), rc=rc, output="ImportError: libmkl_intel_lp64.so.2\n")
    assert exit_.value.code == 1
    err = capsys.readouterr().err
    assert reason in err and "libmkl_intel_lp64.so.2" in err


def test_preflight_needs_the_tiles_the_node_will_use(tmp_path):
    cfg = AegisConfig(models=[ModelConfig(model="m", instances=2, tensor_parallel_size=4)])
    (cmd,) = _preflight(tmp_path, cfg)
    assert "if tiles < 8:" in Path(cmd[-1]).read_text()


@needs_bash
def test_preflight_script_runs_and_feeds_the_check_to_python(tmp_path):
    (cmd,) = _preflight(tmp_path / "a", _ergo_cfg())
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "python").write_text('#!/bin/bash\ncat > "$STUB_OUT/python.stdin"\necho "python 3.12 ok"\n')
    (stubs / "python").chmod(0o755)
    (stubs / "ls").write_text("#!/bin/bash\necho 26.181.0\n")
    (stubs / "ls").chmod(0o755)
    run = run_with_stubs(Path(cmd[-1]).read_text(), tmp_path)
    assert run["returncode"] == 0, run["stderr"]
    fed = (tmp_path / "out" / "python.stdin").read_text()
    assert "import vllm" in fed and 'entry_points(group="vllm.general_plugins")' in fed


def test_failing_latest_link_update_does_not_fail_a_healthy_launch(tmp_path, monkeypatch, capsys):
    # Two runs in one local_runs/ can race on the 'latest' links; with
    # `aegis launch ... || exit 1` an exception here would end a healthy job.
    cfg = AegisConfig(models=[ModelConfig(model="m", tensor_parallel_size=12)])
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    cfg.endpoints_file = str(tmp_path / "local_runs" / "20260101_000000" / "aegis_endpoints.txt")
    with patch.object(launcher, "_get_allocated_nodes", return_value=fake_nodes(1)), \
         patch.object(launcher, "_popen_with_retry", return_value=_proc(None)), \
         patch.object(launcher.subprocess, "Popen"), \
         patch.object(launcher, "_wait_for_instances", return_value=[(NODE, 8000)]), \
         patch.object(Path, "symlink_to", side_effect=FileExistsError("raced")):
        launcher.launch_instances(cfg)
    assert "could not update" in capsys.readouterr().err
    assert (tmp_path / "local_runs" / "20260101_000000" / "aegis_endpoints.txt").read_text() == f"{NODE}:8000\n"


def test_instance_that_exits_after_becoming_healthy_is_not_returned():
    # Copilot review on PR #7: a ready endpoint's process was never checked
    # again, so an instance that died while others were still starting was
    # reported healthy and the job idled with no server.
    calls = {"n": 0}

    def poll():  # alive at the first check, exited from the second on
        calls["n"] += 1
        return None if calls["n"] == 1 else 1

    dies = MagicMock(returncode=1)
    dies.poll.side_effect = poll
    eps = [(NODE, 8000), (NODE, 8001)]
    healthy, _ = _wait(eps, ok={8000}, timeout=[600, 5], procs=[dies, _proc(None)])
    assert healthy == []
    assert calls["n"] >= 2


def test_instances_that_did_not_come_up_are_stopped_and_deregistered(tmp_path, monkeypatch):
    # Copilot review on PR #7: with another instance healthy, a timed-out
    # instance kept running, and the heartbeat could register it later.
    nodes = fake_nodes(2)
    cfg = AegisConfig(models=[ModelConfig(model="m", instances=2, tensor_parallel_size=12)])
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    cfg.endpoints_file = str(tmp_path / "run" / "aegis_endpoints.txt")
    procs = [_proc(None), _proc(None)]
    heartbeats = [_proc(None), _proc(None)]
    with patch.object(launcher, "_get_allocated_nodes", return_value=nodes), \
         patch.object(launcher, "_popen_with_retry", side_effect=procs), \
         patch.object(launcher.subprocess, "Popen", side_effect=heartbeats) as popen, \
         patch.object(launcher, "_wait_for_instances", return_value=[(nodes[0], 8000)]):
        launcher.launch_instances(cfg)
    assert procs[1].terminate.called and not procs[0].terminate.called
    assert heartbeats[0].terminate.called and not heartbeats[1].terminate.called
    registered = [[a for a in call.args[0] if a.startswith("vllm-")] for call in popen.call_args_list]
    assert registered == [[f"vllm-{n}-8000:{n}:8000:m" for n in nodes], [f"vllm-{nodes[0]}-8000:{nodes[0]}:8000:m"]]
    assert (tmp_path / "run" / "aegis_endpoints.txt").read_text() == f"{nodes[0]}:8000\n"


class _ManualClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_slow_probe_does_not_time_out_a_healthy_instance():
    # Copilot review on PR #7: probes ran one after another against a shared
    # deadline, so a slow first probe used up the second endpoint's timeout
    # and the healthy second instance was failed without being probed.
    clock = _ManualClock()

    def open_(url, timeout):
        if ":8000/" in url:
            clock.now += 10  # the first endpoint hangs for 10 s
            raise urllib.error.URLError("timed out")
        resp = MagicMock(status=200)
        resp.__enter__.return_value = resp
        return resp

    opener = MagicMock()
    opener.open.side_effect = open_
    eps = [(NODE, 8000), (NODE, 8001)]
    with patch.object(launcher.urllib.request, "build_opener", return_value=opener), \
         patch.object(launcher.time, "sleep", side_effect=lambda s: setattr(clock, "now", clock.now + s)), \
         patch.object(launcher.time, "monotonic", clock):
        healthy = launcher._wait_for_instances(eps, timeout=[30, 5], procs=[_proc(None), _proc(None)])
    assert (NODE, 8001) in healthy


def test_each_instance_gets_its_own_deadline_from_its_own_start():
    # An instance launched late gets its whole timeout, counted from its launch.
    clock = _ManualClock()
    clock.now = 100.0
    calls = {"n": 0}

    def open_(url, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("refused")
        resp = MagicMock(status=200)
        resp.__enter__.return_value = resp
        return resp

    opener = MagicMock()
    opener.open.side_effect = open_
    with patch.object(launcher.urllib.request, "build_opener", return_value=opener), \
         patch.object(launcher.time, "sleep", side_effect=lambda s: setattr(clock, "now", clock.now + s)), \
         patch.object(launcher.time, "monotonic", clock):
        healthy = launcher._wait_for_instances([(NODE, 8000)], poll_interval=10, timeout=[25],
                                               procs=[_proc(None)], started=[95.0])
    assert healthy == [(NODE, 8000)]  # ready at t=120, within 95 + 25


def test_fast_failures_retry_while_a_slow_probe_runs():
    # Copilot review on PR #7: results were settled only after the whole
    # cycle, so an endpoint healthy after 0.5 s timed out (deadline 1 s)
    # because another probe took 1.2 s. Real time, about 1.2 s.
    import time as real_time
    t0 = real_time.monotonic()

    def open_(url, timeout):
        if ":8000/" in url:
            real_time.sleep(1.2)
            raise urllib.error.URLError("slow")
        if real_time.monotonic() - t0 < 0.5:
            raise urllib.error.URLError("refused")
        resp = MagicMock(status=200)
        resp.__enter__.return_value = resp
        return resp

    opener = MagicMock()
    opener.open.side_effect = open_
    eps = [(NODE, 8000), (NODE, 8001)]
    with patch.object(launcher.urllib.request, "build_opener", return_value=opener):
        healthy = launcher._wait_for_instances(eps, poll_interval=0.05, timeout=[1.0, 1.0],
                                               procs=[_proc(None), _proc(None)])
    assert healthy == [(NODE, 8001)]


def test_process_that_exits_during_its_last_probe_is_not_returned():
    # Copilot review on PR #7: the process was checked before the probe but
    # not before returning, so an instance that died during the final cycle
    # was returned healthy.
    proc = MagicMock(returncode=1)
    proc.poll.side_effect = [None] + [1] * 10  # alive at the first check, then gone
    healthy, _ = _wait([(NODE, 8000)], ok={8000}, timeout=600, procs=[proc])
    assert healthy == []
