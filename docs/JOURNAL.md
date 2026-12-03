# Engineering journal: Aegis on the current Aurora stack, and Ergo

Read this before working on the `ergo-support` branch, and append to it after. Entries are newest last. Each one records what was done, what was learned and what comes next, failures included. PBS job ids refer to Aurora jobs.

## Resume here (status as of 2026-12-03)

**Goal.** Launch Amazon Ergo (1.1T MoE, MXFP4, a 626 GB plain checkpoint) and the existing gpt-oss setups with Aegis on the current Aurora stack. The work tracks four ExaForge issues (Aegis has issues disabled):
- #14: current stack, pinned module, fail fast, hf_token;
- #16: pipeline parallelism and multi-node instances;
- #17: per-model env and serve flags, startup timeout, numa, prewarm;
- #18: broadcast-stage and serve a 626 GB checkpoint.

**Where.** Branch `ergo-support` of `ogkdmr/Aegis` in the worktree `~/wt/aegis-ergo` (based on main `3ee0bd2`), with a draft PR to `main`. Do not modify `~/phd/Aegis`: ExaForge's env imports it as an editable install.

**State.**
- Implemented and unit-tested (`pytest`: 154 passed, all green). Every item of the four issues is done, plus multi-dir staging (`stage_dirs`) for checkpoints larger than one tmpfs.
- Defaults reproduce main's rendered scripts byte for byte (`tests/golden/`). There are two intended exceptions:
  - the conda-mode `OCL_ICD_*` path now comes from `$CMPLR_ROOT`;
  - the PBS script now has `aegis launch ... || exit 1`.
- Not yet run on Aurora: anything that needs a GPU node. The validation jobs are listed in the PR description and in the last entry below.

**Next, in order.**
1. Run the validation jobs: 1-node Ergo, gpt-oss regression, fail-fast with a broken conda pack, 2-node Ergo.
2. Fix whatever they surface, then record staging time, time to healthy and memory headroom in ExaForge `plans/swarm.md` (#18 acceptance).
3. Then: stage only each node's pipeline-stage shards for multi-node instances (#18 item 4), and switch `PYTHONPATH` to `~/ergo/plugin` once Ergo's `chat-features` is merged.

**Test.** `cd ~/wt/aegis-ergo && PYTHONPATH=src ~/.conda/envs/exaforge-env/bin/python -m pytest -q`. `PYTHONPATH` must win over the editable install of `~/phd/Aegis`.

**Ground rules.**
- Atomic commits, authored `ogkdmr <ogokdemir@uchicago.edu>`, with no co-author trailers.
- Never use bare `git stash`: worktrees share the stash.
- The debug queue allows one running job per user, up to 2 nodes and 1 hour.
- Compute nodes refuse SSH from login nodes; use batch jobs or `qsub -I`.

## 2026-12-03: survey of main and of the stack

**Read:**
- Aegis main;
- ExaForge #13–#18 and `plans/swarm.md` (the working `frameworks/2026.1.0` recipe in `scripts/spike_vllm_frameworks.pbs` and `vllm_node.sh`);
- Ergo-Aurora-Deploy (`README.md`, `scripts/serve_ergo.sh` on `chat-features`);
- vLLM 0.26.1.dev in `frameworks/2026.1.0`;
- PALS `mpiexec(1)`.

**Facts that shaped the design:**
- **vLLM multi-node with the mp backend** (`engine/arg_utils.py`, `config/parallel.py`, `v1/executor/multiproc_executor.py`, `entrypoints/cli/serve.py`):
  - `local_world_size = TP*PP*DP/nnodes`, so each node uses 12 tiles.
  - Node *i* runs global ranks `i*local_world_size + local_rank`.
  - With `nnodes > 1`, `torch.distributed` initializes at `tcp://<master_addr>:<master_port>` (default port 29501).
  - `--headless` sets `api_server_count = 0`. A node with `node_rank_within_dp > 0` then only runs a `MultiprocExecutor`.
  - The leader's message queues bind `VLLM_HOST_IP`, so every node needs its HSN address there (Aegis already sets it).
- **PALS `mpiexec`:**
  - It aborts the whole application when a rank exits non-zero (`--abort-on-failure`, the default).
  - It binds each rank to one hardware thread by default (`--cpu-bind thread`, depth 1). The instance script's `numactl --cpunodebind=0` was silently widening that; without numactl an instance would run on one thread.
  - `-o`/`-e` files are written on the rank's node. Main's logs in `$TMPDIR/aegis-logs` therefore lived in each compute node's `/tmp` and vanished at job end.
- **`frameworks/2026.1.0`:**
  - It depends on `oneapi/release/2026.1.0`, `hdf5` and `pti-gpu`.
  - It sets `CCL_PROCESS_LAUNCHER=pmix` (must become `None` for vLLM's mp backend), `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, and `PYTHONPATH` to Advisor's python API.
  - The oneAPI module sets `CMPLR_ROOT`, and `$CMPLR_ROOT/lib/libintelocl.so` exists. That replaces the dangling `/opt/aurora/25.190.0/...` path.
- **Compute node storage** (job 9158521, from the coordinator):
  - `/tmp` and `/dev/shm` are separate tmpfs mounts of 504G each (`size=527624644k`; `/tmp` has `mpol=interleave:0-1`), both on 1134 GB of RAM.
  - **Ergo (626.1 GB, 583 GiB) does not fit in `/tmp`.**
- **Ergo checkpoint:** `config.json` has `torch_dtype: bfloat16` and no `auto_map`, so `--trust-remote-code` and `--dtype bfloat16` are no-ops, and the recipe passes neither. Only the plugin on `chat-features` (`~/ergo-chat/plugin`) has the `ergo` tokenizer and parsers; `~/ergo/plugin` (main) does not.
- **Debug queue:** at most 2 nodes and 1 hour, one running job per user.

**Bugs found in main (fixed on the branch unless noted):**
1. `nodes_needed = ceil(instances*TP/12)` undercounts when TP does not divide 12: TP=8 × 3 asked for 2 nodes, then the launch hit `IndexError`. It is now `ceil(instances / instances_per_node)`, which is identical when TP divides 12.
2. `--no-root-write` was passed whenever `download_weights` was set. `configs/single_model.yaml` sets it with an existing `model_source`, so the first node never received the weights.
   - The `download_weights`-without-source path also used `cache_dir=hf_home`, not `hf_home/hub`, and staged a snapshot dir whose symlinks dangle on the other nodes.
3. Apptainer mode left a blank line after `vllm serve ... \`, which ended the command and dropped every flag.
4. Co-located instances wrote one log file (`%r/%h/out.%R` is the same for every `-n 1` launch on a node), and the logs were lost at job end. Instance scripts were deleted after the wait.
5. `startup_timeout` and `registry_port` were dropped by `config_to_yaml`, so `aegis submit` always used 600 s and 8471.
6. `extra_vllm_args` were rendered unquoted: a JSON `--compilation-config` would be brace-expanded by bash.
7. **Not fixed (defaults must not change):** the legacy mode (neither `conda_env` nor `frameworks_module`) never exports `ZE_AFFINITY_MASK`, so packed instances all use tiles 0-3. Use `frameworks_module`.
8. **Not fixed (stale doc):** `docs/platforms/aurora.md` says Aegis runs `tools/vllm_build_all_modelinfo_caches.py` on every node. The template receives the path but never runs it.

## 2026-12-03: implementation

Commits, oldest first, each with tests:
1. A golden baseline, rendered by main from `configs/single_model.yaml`, plus a launch harness that mocks PBS, `mpiexec` and `/health`.
2. `hf_token` is never serialized and travels only as `$HF_TOKEN` through qsub's environment (#14).
3. Config schema and node math (#16, #17).
4. Template flags, env, numa and prewarm from per-model settings (#17).
5. `frameworks_module` mode, and no hard-coded stack paths (#14).
6. `bcast --files-from`, with tar errors now fatal.
7. Plain-checkpoint staging over `stage_dirs` plus the capacity check (#18).
8. Multi-node instances (#16).
9. Fail fast, kept scripts and logs, and the one-node env preflight (#14, #17).
10. Example configs.

Docs come last.

**Decisions:**
- **Multi-node rank from the hostname**, not from PALS rank order:
  - one script and one `mpiexec -n k --ppn 1 --hosts n0,..` per instance;
  - each node matches `hostname -s` against the rendered node list and fails loudly if it is not in it;
  - the group shares one mpiexec, so abort-on-failure turns any node's death into node 0's death, and `/health` then fails;
  - the script exits 1 after vLLM returns (main exits 0), so even a clean exit stops the group.
- **Master port** `port_start + 12`: the first port above any API port Aegis assigns on a node, skipping the registry port. It is deterministic, so nodes need no handshake.
- **Shell quoting in Python.** `extra_vllm_args` and `env` values are `shlex.quote`d by the launcher, not by a Jinja filter, because `tests/test_bigscale_fixes.py` renders the template with a bare Jinja environment. For the same reason, new template variables get their defaults in a `{% set %}` header.
- **Env values are literal** (single-quoted). A YAML boolean is rejected (`true` would become `True`).
- **Preflight by template inheritance.** `preflight.sh.j2` extends `instance.sh.j2` and replaces `{% block command %}`, so the check runs in exactly the instances' environment. It imports torch, vLLM and every `vllm.general_plugins` entry point: vLLM itself only logs plugin import errors, which then surface late as "unsupported architecture".
- **Multi-dir staging** (coordinator request after the tmpfs measurement):
  - one `bcast --files-from` per stage dir, with each file read from Lustre once;
  - the `*.safetensors` shards are placed largest first on the mount with the most free space left (balanced, so each tmpfs keeps room for vLLM's own `/dev/shm` use);
  - one more broadcast carries a tree of symlinks built in the run dir, so every node sees `/tmp/<name>`.

  Measured plan for Ergo: 312.2 GB on `/tmp` and 313.9 GB on `/dev/shm` with 32 symlinks, leaving about 574 GB of MemAvailable. With `/tmp` alone, the check fails with the numbers and the `stage_dirs` hint.
- **`stage_weights: false`** (per model) is an addition to the contract. With `/tmp` alone, the only other way to serve Ergo would have been in place from Lustre (the recipe's 560 s path), and nothing offered that.

**Verified locally:**
- the bcast build (`mpicc -Wall`, no warnings) and MPI-singleton runs on a login node: the whole-tree copy is unchanged, a list copy works, and a missing listed entry exits 1;
- an end-to-end `stage_weights` with the real bcast binary, across the login node's root filesystem and `/dev/shm`: shards on `/dev/shm`, symlinks in the presented dir, and every file `cmp`-identical through the links;
- rendered scripts pass `bash -n`;
- the stubbed runs check the exact `vllm` argv of each node of a 2-node instance, and that the preflight's heredoc reaches Python.

**Failures and false starts:**
- To keep the `hf_token` change in its own commit, I first tried to restore token serialization temporarily. The permission classifier blocked that, rightly. I committed the token change on main's files first instead, then restored the schema work from a scratch copy.
- The first end-to-end staging run put every shard in the primary dir, because both test dirs were on one filesystem. That is correct (splitting within one mount buys nothing), but it left the split untested. I reran with the real `/dev/shm` as the second dir.
- Two of my tests were wrong: one expected no RAM check for a half-tmpfs layout, and one patched a function to call `__wrapped__`. Fixing them exposed a dangling "or" in the capacity hint, which is now composed per failure.
- A cleanup `rm` with a glob was refused by a safety check. I used literal paths instead.
