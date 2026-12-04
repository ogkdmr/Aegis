"""aegis bench must not put HF_TOKEN on any command line or in verbose output.

PALS mpiexec exports the whole environment to every rank by default (--genvall),
so ranks inherit HF_TOKEN from aegis's own environment. Before this test the value
was passed as `-env HF_TOKEN <value>` and `export HF_TOKEN=<value>` in the rank
command, which shows in `ps`, in PALS logs and in --verbose output (same class as
the GitHub Copilot finding on `submit --remote`, PR #7)."""
from unittest.mock import patch

from aegis import cli

SECRET = "hf_secret_token_value_123"


def test_bench_keeps_the_token_off_argv_and_logs(tmp_path, monkeypatch, capsys):
    ep = tmp_path / "endpoints.txt"
    ep.write_text("nodeA:8000\nnodeB:8000\n")
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("PBS_O_WORKDIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, *a, **k):
        seen["cmd"] = cmd
        seen["env"] = k.get("env")

        class R:
            returncode = 0
        return R()

    with patch.object(cli.subprocess, "run", side_effect=fake_run):
        cli.main(["bench", "--model", "m", "--endpoints-file", str(ep), "--verbose"])
    assert seen["cmd"], "mpiexec was not invoked"
    assert not any(SECRET in str(part) for part in seen["cmd"])
    out = capsys.readouterr()
    assert SECRET not in out.out and SECRET not in out.err
    # the ranks still get it: mpiexec runs with this process's environment
    assert seen["env"] is None or seen["env"].get("HF_TOKEN") == SECRET
