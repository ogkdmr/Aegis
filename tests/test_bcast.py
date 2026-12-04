"""tools/bcast.c run for real, as a one-rank MPI job (needs mpicc; skipped otherwise)."""
import filecmp
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import REPO_ROOT


def _login_shell(cmd: str, **kw) -> subprocess.CompletedProcess:
    """Run cmd in a login shell, which loads the MPI modules on Aurora."""
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120, **kw)


@pytest.fixture(scope="module")
def bcast(tmp_path_factory) -> Path:
    if shutil.which("bash") is None or _login_shell("command -v mpicc").returncode != 0:
        pytest.skip("mpicc not available")
    out = tmp_path_factory.mktemp("bcast") / "bcast"
    built = _login_shell(f"mpicc -O2 -Wall -o '{out}' '{REPO_ROOT / 'tools' / 'bcast.c'}'")
    assert built.returncode == 0, built.stderr
    return out


def _run(bcast: Path, *args: str) -> subprocess.CompletedProcess:
    quoted = " ".join("'" + a.replace("'", "'\\''") + "'" for a in (str(bcast), *args))
    return _login_shell(quoted)


def _checkpoint(root: Path) -> Path:
    ckpt = root / "my models" / "Ckpt v2"
    (ckpt / "sub dir").mkdir(parents=True)
    (ckpt / "config.json").write_text("{}")
    (ckpt / "sub dir" / "tok.txt").write_text("t")
    for i in (1, 2):
        (ckpt / f"model-0000{i}-of-00002.safetensors").write_bytes(bytes(range(256)) * 1000 * i)
    return ckpt


def test_whole_tree_copy_with_spaces_in_paths(bcast, tmp_path):
    # Copilot review on PR #7: paths were interpolated into shell commands.
    ckpt = _checkpoint(tmp_path)
    dest = tmp_path / "node tmp"
    run = _run(bcast, str(ckpt), str(dest))
    assert run.returncode == 0, run.stdout + run.stderr
    assert not filecmp.dircmp(ckpt, dest / "Ckpt v2").diff_files
    assert (dest / "Ckpt v2" / "sub dir" / "tok.txt").read_text() == "t"


def test_listed_copy_with_spaces_in_paths(bcast, tmp_path):
    ckpt = _checkpoint(tmp_path)
    listing = tmp_path / "run dir" / "stage" / "0_Ckpt v2.list"
    listing.parent.mkdir(parents=True)
    listing.write_bytes(b"config.json\0sub dir\0model-00002-of-00002.safetensors\0")
    target = tmp_path / "node shm" / "Ckpt v2"
    run = _run(bcast, "--files-from", str(listing), str(ckpt), str(target))
    assert run.returncode == 0, run.stdout + run.stderr
    assert sorted(p.name for p in target.iterdir()) == ["config.json", "model-00002-of-00002.safetensors", "sub dir"]
    assert filecmp.cmp(ckpt / "model-00002-of-00002.safetensors", target / "model-00002-of-00002.safetensors", shallow=False)


def test_missing_listed_entry_fails(bcast, tmp_path):
    ckpt = _checkpoint(tmp_path)
    listing = tmp_path / "bad.list"
    listing.write_bytes(b"missing.safetensors\0")
    run = _run(bcast, "--files-from", str(listing), str(ckpt), str(tmp_path / "out"))
    assert run.returncode != 0


def test_newline_in_a_listed_name_cannot_add_entries(bcast, tmp_path):
    # Copilot review on PR #7 (P1): a name containing a newline must stay one
    # entry; split on newlines, "evil\n.." archived the checkpoint's parent.
    ckpt = _checkpoint(tmp_path)
    (ckpt.parent / "secret.txt").write_text("not part of the checkpoint")
    (ckpt / "evil\n..").write_text("x")
    listing = tmp_path / "evil.list"
    listing.write_bytes(b"config.json\0evil\n..\0")
    target = tmp_path / "node tmp" / "Ckpt v2"
    run = _run(bcast, "--files-from", str(listing), str(ckpt), str(target))
    assert run.returncode == 0, run.stdout + run.stderr
    assert sorted(p.name for p in target.iterdir()) == ["config.json", "evil\n.."]
    assert not list(target.parent.rglob("secret.txt"))
    assert "nul character" not in run.stderr  # read with --null, not tar's auto-detection


def test_dereference_copies_the_link_target(bcast, tmp_path):
    ckpt = _checkpoint(tmp_path)
    (tmp_path / "outside.bin").write_bytes(b"outside data")
    (ckpt / "linked.safetensors").symlink_to(tmp_path / "outside.bin")
    listing = tmp_path / "deref.list"
    listing.write_bytes(b"linked.safetensors\0")
    target = tmp_path / "node tmp" / "Ckpt v2"
    run = _run(bcast, "--dereference", "--files-from", str(listing), str(ckpt), str(target))
    assert run.returncode == 0, run.stdout + run.stderr
    staged = target / "linked.safetensors"
    assert not staged.is_symlink() and staged.read_bytes() == b"outside data"


def test_tar_exit_status_1_fails_the_broadcast(bcast, tmp_path):
    # Copilot review on PR #7: GNU tar exits 1 when a file changes while it
    # is read (and pads it with zeros); bcast accepted that as success.
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "tar").write_text('#!/bin/bash\ncase " $* " in *" -cf "*) exit 1 ;; *) cat > /dev/null ;; esac\n')
    (stubs / "tar").chmod(0o755)
    ckpt = _checkpoint(tmp_path)
    quoted = " ".join("'" + a + "'" for a in (str(bcast), str(ckpt), str(tmp_path / "out")))
    run = _login_shell(f"PATH='{stubs}':$PATH {quoted}")
    assert run.returncode != 0
    assert "tar error" in run.stderr


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _finalize(tmp_path, dirs, rank="1"):
    """Run the launcher's per-node finalize step here, as node *rank* of the job."""
    from aegis import launcher
    env = {**os.environ, "PALS_RANKID": rank}
    return subprocess.run([sys.executable, "-I", "-c", launcher._FINALIZE, json.dumps(dirs)],
                          capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60)


def test_private_keeps_the_staged_dir_owner_only_while_it_is_filled(bcast, tmp_path):
    # PR #8 review: a listed copy's archive holds a dir's entries, not the dir,
    # so the dir's mode is the caller's job. While it is filled, --private
    # keeps it 0700, created or existing; then the launcher's finalize step
    # gives it what a whole-tree copy gets.
    ckpt = _checkpoint(tmp_path)
    ckpt.chmod(0o700)
    assert _run(bcast, str(ckpt), str(tmp_path / "whole")).returncode == 0  # the one-stream copy
    listing = tmp_path / "all.list"
    listing.write_bytes(b"".join(os.fsencode(n) + b"\0" for n in sorted(os.listdir(ckpt))))
    target = tmp_path / "node tmp" / ckpt.name
    for existing in (None, 0o755):  # created, then an existing, wider dir
        if existing:
            target.chmod(existing)
        run = _run(bcast, "--private", "--files-from", str(listing), str(ckpt), str(target))
        assert run.returncode == 0, run.stdout + run.stderr
        assert _mode(target) == 0o700 and sorted(os.listdir(target)) == sorted(os.listdir(ckpt))
    assert _finalize(tmp_path, [{"path": str(target), "mode": 0o700, "resident": False}]).returncode == 0
    assert _mode(target) == _mode(tmp_path / "whole" / ckpt.name) == 0o700


def test_a_symlinked_destination_is_refused_and_never_followed(bcast, tmp_path):
    # Copilot review on PR #8 (P1): make_dirs accepted a symlink as the
    # destination, and the mode was set through it: a stale /tmp/Ergo linking
    # to someone's private dir made that dir 0755, and tar wrote into it.
    ckpt = _checkpoint(tmp_path)
    private = tmp_path / "private"
    private.mkdir()
    (private / "notes.txt").write_text("mine")
    private.chmod(0o700)
    dest = tmp_path / "node tmp" / ckpt.name
    dest.parent.mkdir()
    dest.symlink_to(private)
    listing = tmp_path / "all.list"
    listing.write_bytes(b"".join(os.fsencode(n) + b"\0" for n in sorted(os.listdir(ckpt))))
    run = _run(bcast, "--private", "--files-from", str(listing), str(ckpt), str(dest))
    assert run.returncode != 0 and "symlink" in run.stderr
    assert _mode(private) == 0o700 and os.listdir(private) == ["notes.txt"]


def test_a_read_only_checkpoint_is_staged_and_then_given_its_mode(bcast, tmp_path):
    # Copilot review on PR #8 (P1): the final mode was set before tar ran, so a
    # readable 0555 checkpoint gave a 0555 dir that tar could not write into.
    # Now the dir stays private (0700) while it is filled and gets its final
    # mode once every writer is done, as a whole-tree copy ends up.
    ckpt = _checkpoint(tmp_path)
    ckpt.chmod(0o555)
    try:
        assert _run(bcast, str(ckpt), str(tmp_path / "whole")).returncode == 0  # the one-stream copy
        expected = _mode(tmp_path / "whole" / ckpt.name)
        listing = tmp_path / "all.list"
        listing.write_bytes(b"".join(os.fsencode(n) + b"\0" for n in sorted(os.listdir(ckpt))))
        target = tmp_path / "node tmp" / ckpt.name
        run = _run(bcast, "--private", "--files-from", str(listing), str(ckpt), str(target))
        assert run.returncode == 0, run.stdout + run.stderr
        assert _mode(target) == 0o700 and sorted(os.listdir(target)) == sorted(os.listdir(ckpt))
        run = _finalize(tmp_path, [{"path": str(target), "mode": 0o555, "resident": False}])
        assert run.returncode == 0, run.stderr
        assert _mode(target) == expected == 0o555
        # Staging again into the finished, read-only dir works too.
        run = _run(bcast, "--private", "--files-from", str(listing), str(ckpt), str(target))
        assert run.returncode == 0, run.stdout + run.stderr
    finally:
        ckpt.chmod(0o755)
        for d in (tmp_path / "whole" / ckpt.name, tmp_path / "node tmp" / ckpt.name):
            if d.exists():
                d.chmod(0o755)


def test_finalize_refuses_symlinks_and_leaves_the_first_nodes_resident_dir(tmp_path):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    link = tmp_path / "Ergo"
    link.symlink_to(private)
    run = _finalize(tmp_path, [{"path": str(link), "mode": 0o755, "resident": False}])
    assert run.returncode != 0 and "symlink" in run.stderr and _mode(private) == 0o700
    resident = tmp_path / "resident"
    resident.mkdir(mode=0o750)
    spec = [{"path": str(resident), "mode": 0o700, "resident": True}]
    assert _finalize(tmp_path, spec, rank="0").returncode == 0 and _mode(resident) == 0o750  # the source itself
    assert _finalize(tmp_path, spec, rank="1").returncode == 0 and _mode(resident) == 0o700  # a staged copy


# Stand-in for tar on PATH: extractions wait until all of them have started,
# then take their stream slowly, so they really write into one dir at once.
_GATED_TAR = """#!/bin/bash
case " $* " in
  *" -xf "*)
    touch "$TAR_LOG/$$.started"
    while [ "$(ls "$TAR_LOG" | grep -c started)" -lt "$TARS" ] && [ "$SECONDS" -lt 20 ]; do sleep 0.05; done
    date +%s.%N > "$TAR_LOG/$$.begin"
    "$PYTHON" -c "$TRICKLE" | "$REAL_TAR" "$@"; rc=$?
    date +%s.%N > "$TAR_LOG/$$.end"
    exit $rc ;;
  *) exec "$REAL_TAR" "$@" ;;
esac
"""
_TRICKLE = """import sys, time
while True:
    chunk = sys.stdin.buffer.read(16384)
    if not chunk:
        break
    sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
    time.sleep(0.01)
"""


def test_concurrent_listed_copies_into_one_dir(bcast, tmp_path):
    # stage_streams splits a copy into parts broadcast at once into the same
    # target dir: each bcast creates it (mkdir -p, so EEXIST is fine) and its
    # tar extracts only its own top-level entries.
    ckpt = _checkpoint(tmp_path)
    for i in range(3, 9):
        (ckpt / f"model-0000{i}-of-00008.safetensors").write_bytes(bytes([i]) * 50_000 * i)
    (ckpt / "alias.json").symlink_to("config.json")
    ckpt.chmod(0o700)
    names = sorted(os.listdir(ckpt))
    target = tmp_path / "node tmp" / "Ckpt v2"  # does not exist yet
    stubs, log = tmp_path / "stubs", tmp_path / "tar log"
    stubs.mkdir()
    log.mkdir()
    (stubs / "tar").write_text(_GATED_TAR)
    (stubs / "tar").chmod(0o755)
    env = {"TAR_LOG": log, "TARS": 4, "REAL_TAR": shutil.which("tar"), "PYTHON": sys.executable, "TRICKLE": _TRICKLE}
    script = "export " + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    script += f' PATH={shlex.quote(str(stubs))}:"$PATH"; pids=(); '
    for j in range(4):
        listing = tmp_path / f"{j}_Ckpt v2.list"
        listing.write_bytes(b"".join(os.fsencode(n) + b"\0" for n in names[j::4]))
        cmd = shlex.join([str(bcast), "--private", "--files-from", str(listing), str(ckpt), str(target)])
        script += f"{cmd} & pids+=($!); "
    script += 'rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc'
    run = _login_shell(script)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("bcast: Transferred") == 4
    begins = [float(f.read_text()) for f in log.glob("*.begin")]
    ends = [float(f.read_text()) for f in log.glob("*.end")]
    assert len(begins) == len(ends) == 4 and max(begins) < min(ends)  # all four extracting at once
    for root, dirs, files in os.walk(ckpt):
        for name in dirs + files:
            src = Path(root) / name
            dst = target / src.relative_to(ckpt)
            if src.is_symlink():
                assert os.readlink(dst) == os.readlink(src)
            elif src.is_file():
                assert filecmp.cmp(src, dst, shallow=False), dst
            else:
                assert dst.is_dir() and not dst.is_symlink()
    assert sorted(os.listdir(target)) == names and _mode(target) == 0o700
