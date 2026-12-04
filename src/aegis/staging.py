"""Where model weights are staged on each node, and whether they fit.

Aegis broadcasts weights once from the parallel filesystem to node-local
dirs with tools/bcast.c. This module plans that layout and checks node
capacity before anything is copied; launcher.py runs the broadcasts.

A model_source that is a plain checkpoint directory (config.json at the
top) is staged to {stage_dirs[0]}/<basename> and served by path. With
several stage_dirs its weight shards are spread over them and symlinked
into the first, so vLLM still sees one directory. Anything else (a Hugging
Face cache tree, models--<org>--<name> with snapshots/, or e.g. a GGUF
file) is staged into {hf_home}/hub as before and served by model name.
"""

import json
import os
import shutil
import stat
import sys
import tarfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from .config import AegisConfig, ModelConfig

GB = 10**9
BCAST_BUFFER = 2**30  # bytes each running bcast holds on every node (BUFFER_SIZE in tools/bcast.c)
SHARD_SUFFIX = ".safetensors"
RAM_FILESYSTEMS = ("tmpfs", "ramfs")
MOUNTS_FILE = "/proc/self/mounts"
MEMINFO_FILE = "/proc/meminfo"


class StagingError(Exception):
    """The weights cannot be staged as configured; the message says what to change."""


def checkpoint_format(path: str | Path) -> str:
    """Classify a model_source: "plain" (a checkpoint directory with
    config.json), "hf_cache" (an HF cache tree with snapshots/), or "other"
    (staged and served like an HF cache tree, as before).

    A path that does not exist yet is classified by name: HF cache trees are
    named models--<org>--<name>.
    """
    p = Path(path)
    if not p.exists():
        return "hf_cache" if p.name.startswith("models--") else "plain"
    if p.parent.name == "snapshots":
        raise StagingError(
            f"model_source {p} is a snapshot inside a Hugging Face cache; "
            "use the models--<org>--<name> directory above it"
        )
    if (p / "config.json").is_file():
        return "plain"
    if (p / "snapshots").is_dir():
        return "hf_cache"
    return "other"


def source_path(m: ModelConfig) -> Path:
    """m.model_source as an absolute, normalized path.

    Symlinks are kept, not resolved: a link's own name is the staged name.
    A source with no name to stage under (e.g. "/") is refused.
    """
    source = Path(os.path.abspath(m.model_source))
    if not source.name:
        raise StagingError(f"{m.model}: model_source {m.model_source!r} has no directory name to stage under")
    return source


def served_path(m: ModelConfig, stage_dirs: list[str]) -> Optional[str]:
    """Directory vLLM serves for this model, or None to serve it by model name."""
    if not m.model_source:
        return None
    source = source_path(m)
    if checkpoint_format(source) != "plain":
        return None
    if not m.stage_weights:
        return str(source)
    return f"{stage_dirs[0]}/{source.name}"


def hub_cache(m: ModelConfig) -> Optional[str]:
    """HF hub cache to serve an unstaged HF cache tree from, or None."""
    if m.model_source and not m.stage_weights:
        source = source_path(m)
        if checkpoint_format(source) == "hf_cache":
            return str(source.parent)
    return None


@dataclass
class Copy:
    """One broadcast to every node: source, or its listed top-level entries, into target."""
    source: Path
    target: str                          # directory the data lands in on each node
    nbytes: int
    entries: Optional[list[str]] = None  # None copies the whole tree
    no_root_write: bool = False          # the first node already holds target
    dereference: bool = False            # copy what symlinks point to (tar --dereference)


@dataclass
class StagePlan:
    copies: list[Copy] = field(default_factory=list)
    # Symlinks to create on every node, per served dir: {dir: {name: shard path}}
    links: dict[str, dict[str, str]] = field(default_factory=dict)
    # Bytes staged per mount point, including the conda env and apptainer image.
    # A mount that only receives data already there is listed with 0.
    usage: dict[str, int] = field(default_factory=dict)


def tree_bytes(path: str | Path, follow: bool = False) -> int:
    """Bytes tar sends for path: regular files only. A symlink at path itself
    is followed; symlinks inside it only with follow (tar --dereference)."""
    try:
        st = os.stat(path)
        if not stat.S_ISDIR(st.st_mode):
            return st.st_size if stat.S_ISREG(st.st_mode) else 0
        total = 0
        for root, _dirs, files in os.walk(path, followlinks=follow):
            for name in files:
                st = (os.stat if follow else os.lstat)(os.path.join(root, name))
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
        return total
    except FileNotFoundError as exc:
        raise StagingError(f"{path}: broken symlink or missing file: {exc.filename}") from exc


def entry_bytes(entry: Path, dereference: bool = False) -> int:
    """Bytes tar sends for one listed entry of a copy: a symlink is sent as
    a link (nothing), unless dereferenced, when its target counts."""
    if dereference:
        return tree_bytes(entry, follow=True)
    return 0 if entry.is_symlink() else tree_bytes(entry)


def split_copy(copy: Copy, parts: int) -> list[Copy]:
    """Split a copy of listed entries into up to `parts` copies of about
    equal size, to broadcast at once.

    Entries go largest first to the part with the fewest bytes so far (then
    the fewest entries, so that no part is empty). A whole-tree copy
    (entries None) is one stream and is returned as it is.
    """
    if copy.entries is None or parts < 2 or len(copy.entries) < 2:
        return [copy]
    sizes = {name: entry_bytes(copy.source / name, copy.dereference) for name in copy.entries}
    groups: list[list[str]] = [[] for _ in range(min(parts, len(copy.entries)))]
    totals = [0] * len(groups)
    for name in sorted(copy.entries, key=lambda n: (-sizes[n], n)):
        i = min(range(len(groups)), key=lambda i: (totals[i], len(groups[i])))
        groups[i].append(name)
        totals[i] += sizes[name]
    return [replace(copy, nbytes=total, entries=sorted(group)) for group, total in zip(groups, totals)]


def _within(root: Path, path: str) -> bool:
    real_root = os.path.realpath(root)
    return os.path.commonpath([real_root, os.path.realpath(path)]) == real_root


def _keeps_source(path: str, root: Path) -> bool:
    """True if the symlink at path, copied as a link, would not stand alone:
    it resolves outside root, or it is absolute (naming the source tree)."""
    return os.path.isabs(os.readlink(path)) or not _within(root, path)


def _links_outside(entry: Path, root: Path) -> bool:
    """True if entry is, or contains, a symlink that must be copied through.

    tar copies a symlink as a link. One that resolves outside root dangles in
    the staged copy (or quietly points back at the shared filesystem), and an
    absolute one keeps reading the source even when its target is inside it.
    Relative links within root stay links.
    """
    if entry.is_symlink():
        return _keeps_source(str(entry), root)
    if entry.is_dir():
        for dirpath, dirnames, filenames in os.walk(entry):
            for name in dirnames + filenames:
                path = os.path.join(dirpath, name)
                if os.path.islink(path) and _keeps_source(path, root):
                    return True
    return False


def unpacked_bytes(archive: str) -> int:
    """Bytes a tar archive (e.g. a conda pack) expands to.

    Reading a compressed archive takes a while (about 50 s for a 4.8 GB
    pack), so the result is cached per archive path, size and mtime under
    $XDG_CACHE_HOME/aegis (default ~/.cache/aegis).
    """
    st = os.stat(archive)
    key = f"{os.path.realpath(archive)}:{st.st_size}:{st.st_mtime_ns}"
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "aegis" / "unpacked_sizes.json"
    try:
        sizes = json.loads(cache.read_text())
    except (OSError, ValueError):
        sizes = {}
    if key not in sizes:
        print(f"Measuring the unpacked size of {archive} (once per archive) ...", file=sys.stderr)
        total = 0
        try:
            with tarfile.open(archive, "r|*") as tar:
                for member in tar:
                    if member.isreg():
                        total += member.size
        except (tarfile.TarError, OSError) as exc:
            raise StagingError(f"{archive} is not a readable tar archive: {exc}") from exc
        sizes[key] = total
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(sizes))
            os.replace(tmp, cache)
        except OSError:
            pass  # measuring again next time is fine
    return sizes[key]


def read_mounts(mounts_file: str = MOUNTS_FILE) -> dict[str, str]:
    """Mount point -> filesystem type (the last mount on a point wins)."""
    mounts = {}
    with open(mounts_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                mounts[parts[1].replace("\\040", " ")] = parts[2]
    return mounts


def mount_of(path: str | Path, mounts: dict[str, str]) -> str:
    """Mount point holding path (or, if it does not exist yet, its nearest parent)."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    real = os.path.realpath(p)
    best = "/"
    for point in mounts:
        inside = real == point or real.startswith(point.rstrip("/") + "/")
        if inside and len(point) > len(best):
            best = point
    return best


def mem_available(meminfo_file: str = MEMINFO_FILE) -> int:
    """MemAvailable in bytes."""
    with open(meminfo_file) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise StagingError(f"MemAvailable not found in {meminfo_file}")


def _same_path(a: str | Path, b: str | Path) -> bool:
    return os.path.realpath(a) == os.path.realpath(b)


def _whole_copy(source: Path, target: str) -> Copy:
    """Copy all of source into target.

    A symlinked source is copied through the link: tar would archive the
    link itself. A linked directory is copied by listing its entries
    (`tar -C <link>` follows the link), a linked file with --dereference.
    When the first node already holds target (e.g. a download into it),
    that node is skipped.
    """
    linked = source.is_symlink()
    entries = sorted(os.listdir(source)) if linked and source.is_dir() else None
    return Copy(source, target, tree_bytes(source), entries=entries,
                no_root_write=_same_path(source, target),
                dereference=linked and not source.is_dir())


def plan_staging(config: AegisConfig, mounts: Optional[dict[str, str]] = None) -> StagePlan:
    """Decide what every node receives and where.

    Weight shards of a plain checkpoint are placed largest first on the
    stage dir whose filesystem has the most free space left; everything
    else stays in the first (primary) stage dir.
    """
    mounts = read_mounts() if mounts is None else mounts
    plan = StagePlan()
    free_left: dict[str, int] = {}

    def free(mount: str) -> int:
        if mount not in free_left:
            free_left[mount] = shutil.disk_usage(mount).free
        return free_left[mount]

    def account(dest: str, nbytes: int) -> str:
        """Record nbytes more on dest's mount (0 for data already there)."""
        mount = mount_of(dest, mounts)
        free_left[mount] = free(mount) - nbytes
        plan.usage[mount] = plan.usage.get(mount, 0) + nbytes
        return mount

    # The env is staged first, into /tmp (the instance script expects it
    # there). A conda pack is then unpacked next to its archive, which stays.
    for name, env_file in (("conda_env", config.conda_env), ("apptainer_image", config.apptainer_image)):
        if env_file:
            if not Path(env_file).exists():
                raise StagingError(f"{name} {env_file} does not exist")
            nbytes = tree_bytes(env_file)
            if name == "conda_env":
                nbytes += unpacked_bytes(env_file)
            account("/tmp", nbytes)

    stage_dirs = config.stage_dirs
    for d in stage_dirs:
        free(mount_of(d, mounts))
    staged: dict[str, Path] = {}  # target dir -> source staged there
    for m in config.models:
        if not m.model_source:
            continue
        source = source_path(m)
        if not m.stage_weights:
            # Served in place: nothing to copy, but a source in RAM (tmpfs)
            # still leaves less memory, so its mount joins the RAM check.
            account(str(source), 0)
            continue
        if not source.exists():
            raise StagingError(f"{m.model}: model_source {source} does not exist")
        plain = checkpoint_format(source) == "plain"
        target = f"{stage_dirs[0]}/{source.name}" if plain else f"{config.hf_home}/hub/{source.name}"
        if target in staged:
            if _same_path(staged[target], source):
                continue  # another model entry serves the same weights
            raise StagingError(
                f"{staged[target]} and {source} would both be staged to {target}; "
                "rename one of the directories"
            )
        staged[target] = source
        # Top-level entries that are, or hold, symlinks to outside the source
        # are copied through those links; in-tree links stay links.
        external = {e.name for e in source.iterdir() if _links_outside(e, source)} if plain else set()
        # A plain checkpoint for one stage dir, with nothing to dereference, is
        # copied whole; with several streams its entries are listed, so that
        # the launcher can split them over the streams.
        if not plain or (len(stage_dirs) == 1 and not external and config.stage_streams == 1):
            copy = _whole_copy(source, target)
            plan.copies.append(copy)
            # The first node, where this check runs, already holds a no_root_write copy.
            account(target, 0 if copy.no_root_write else copy.nbytes)
            continue

        primary = target

        # Dereferenced entries count their targets; in-tree links are sent as
        # links, so they count nothing.
        sizes = {e.name: entry_bytes(e, e.name in external) for e in source.iterdir()}
        shards = [n for n in sizes if n.endswith(SHARD_SUFFIX) and (source / n).is_file()
                  and (n in external or not (source / n).is_symlink())]
        # A stage dir may already hold the source (e.g. a download into it): the
        # first node skips that copy, and its bytes are already on the mount.
        resident = {d: _same_path(source, f"{d}/{source.name}") for d in stage_dirs}
        placed = {d: [] for d in stage_dirs}
        placed[stage_dirs[0]] = [n for n in sizes if n not in shards]
        account(primary, 0 if resident[stage_dirs[0]] else sum(sizes[n] for n in placed[stage_dirs[0]]))
        for name in sorted(shards, key=lambda n: (-sizes[n], n)):
            d = max(stage_dirs, key=lambda d: free_left[mount_of(d, mounts)])
            placed[d].append(name)
            account(f"{d}/{source.name}", 0 if resident[d] else sizes[name])
        for d, names in placed.items():
            for dereference in (False, True):
                group = sorted(n for n in names if (n in external) == dereference)
                if group:
                    plan.copies.append(Copy(source, f"{d}/{source.name}", sum(sizes[n] for n in group),
                                            entries=group, no_root_write=resident[d],
                                            dereference=dereference))
        links = {n: f"{d}/{source.name}/{n}" for d in stage_dirs[1:] for n in sorted(placed[d])}
        if links:
            plan.links[primary] = links
    return plan


def check_capacity(
    plan: StagePlan,
    config: AegisConfig,
    mounts: Optional[dict[str, str]] = None,
    meminfo_file: str = MEMINFO_FILE,
) -> list[str]:
    """Fail fast if the plan does not fit; return a per-mount summary otherwise.

    Each mount's free space (df) must hold what is staged on it. RAM-backed
    mounts (tmpfs) also draw on the node's memory: what they hold together
    must leave ram_headroom_gb of MemAvailable for vLLM and anything else
    running on the node, and still do so while the broadcasts that run at
    once (up to stage_streams) hold their buffers. Checked on this node;
    Aurora nodes are identical.
    """
    mounts = read_mounts() if mounts is None else mounts
    summary, problems, hints = [], [], []
    in_ram, uses_ram = 0, False
    for mount, need in sorted(plan.usage.items()):
        fstype = mounts.get(mount, "?")
        if fstype in RAM_FILESYSTEMS:
            # Checked even when need is 0: weights already in RAM leave less
            # MemAvailable, which the check below must still compare.
            uses_ram = True
            in_ram += need
        if not need:
            continue
        free = shutil.disk_usage(mount).free
        summary.append(f"{mount} ({fstype}): {need / GB:.1f} GB of {free / GB:.1f} GB free")
        if need > free:
            problems.append(f"{mount} ({fstype}) needs {need / GB:.1f} GB but has {free / GB:.1f} GB free")
            if len(config.stage_dirs) == 1:
                hints.append("spread the weights over more RAM-backed dirs, e.g. stage_dirs: [/tmp, /dev/shm]")
    if uses_ram:
        avail = mem_available(meminfo_file)
        left = avail - in_ram
        # Freed when staging ends, but the staged data is all in memory by then.
        n = config.stage_streams
        running = min(n, sum(len(split_copy(c, n)) for c in plan.copies))
        buffers = running * BCAST_BUFFER
        summary.append(
            f"RAM: {in_ram / GB:.1f} GB staged in memory leaves {left / GB:.1f} GB "
            f"of {avail / GB:.1f} GB MemAvailable (ram_headroom_gb: {config.ram_headroom_gb:g})"
            + (f"; {running} broadcast buffer(s) take {buffers / GB:.1f} GB more while staging" if running else "")
        )
        if left < config.ram_headroom_gb * GB:
            problems.append(
                f"staging {in_ram / GB:.1f} GB into RAM-backed dirs would leave {left / GB:.1f} GB "
                f"of the node's {avail / GB:.1f} GB MemAvailable, below ram_headroom_gb "
                f"({config.ram_headroom_gb:g} GB) kept for vLLM workers and other processes"
            )
            hints.append("lower ram_headroom_gb if the node can spare the memory")
        elif left - buffers < config.ram_headroom_gb * GB:
            problems.append(
                f"while staging, {running} concurrent broadcast(s) hold {buffers / GB:.1f} GB of buffers "
                f"({BCAST_BUFFER / 2**30:g} GiB each, on every node), which with the {in_ram / GB:.1f} GB "
                f"staged in memory would leave {(left - buffers) / GB:.1f} GB of the node's "
                f"{avail / GB:.1f} GB MemAvailable, below ram_headroom_gb ({config.ram_headroom_gb:g} GB)"
            )
            if n > 1:
                hints.append("lower stage_streams")
            hints.append("lower ram_headroom_gb if the node can spare the memory")
    if problems:
        hints.append("set stage_weights: false on a model to load it from model_source instead")
        raise StagingError(
            "model weights do not fit on the node:\n  " + "\n  ".join(problems)
            + "\nTo fix: " + "; or ".join(dict.fromkeys(hints)) + "."
        )
    return summary
