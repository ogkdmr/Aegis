# Engineering journal: Aegis on the current Aurora stack, and Ergo

Read this before working on the `ergo-support` branch, and append to it after. Entries are newest last. Each one records what was done, what was learned and what comes next, failures included. PBS job ids refer to Aurora jobs.

## Resume here (status as of 2026-12-04)

**Goal.** Launch Amazon Ergo (1.1T MoE, MXFP4, a 626 GB plain checkpoint) and the existing gpt-oss setups with Aegis on the current Aurora stack. The work tracks four ExaForge issues (Aegis has issues disabled):
- #14: current stack, pinned module, fail fast, hf_token;
- #16: pipeline parallelism and multi-node instances;
- #17: per-model env and serve flags, startup timeout, numa, prewarm;
- #18: broadcast-stage and serve a 626 GB checkpoint.

**Where.** Branch `ergo-support` of `ogkdmr/Aegis` in the worktree `~/wt/aegis-ergo` (based on main `3ee0bd2`). Draft PR: https://github.com/ogkdmr/Aegis/pull/7. Do not modify `~/phd/Aegis`: ExaForge's env imports it as an editable install.

**State.**
- Implemented and unit-tested (`pytest`: 259 passed). Every item of the four issues is done, plus multi-dir staging (`stage_dirs`) for checkpoints larger than one tmpfs.
- Reviews found and fixed:
  - eight problems from an independent review;
  - seven from GitHub Copilot's inline review of PR #7;
  - seven more from Copilot's PR-conversation reviews;
  - two from Copilot's round 4;
  - four from round 5, plus the leftover values from main that its audit had listed;
  - two from round 6;
  - five from round 7, the final round.

  See the 2026-12-03 review entry and the Copilot entries below.
- Defaults reproduce main's rendered scripts byte for byte (`tests/golden/`). There are two intended exceptions:
  - the conda-mode `OCL_ICD_*` path now comes from `$CMPLR_ROOT`;
  - the PBS script now has `aegis launch ... || exit 1`.
- **Validated on Aurora (2026-12-04, job 9158909):** 1-node Ergo through `aegis launch`. That covers staging over `/tmp` + `/dev/shm`, preflight, a healthy endpoint, all API probes and ExaForge's smoke test (see the entry below).
- **Validated on Aurora (job 9159053):** the gpt-oss regression in module mode.
- Still to validate: fail-fast with the old conda pack, and 2-node Ergo.
- The Copilot fixes landed after those runs. `bcast.c` now starts tar with `posix_spawnp` instead of a shell (unit-tested as a one-rank MPI job), so re-run one staging job (1-node Ergo or the gpt-oss regression) before merging.

**Next, in order.**
1. Re-run one staging job on the current HEAD (the bcast spawn change), then the remaining validation jobs: fail-fast with a broken conda pack, and 2-node Ergo. 1-node Ergo and the gpt-oss regression are done.
2. Fix whatever they surface, then record staging time, time to healthy and memory headroom in ExaForge `plans/swarm.md` (#18 acceptance).
3. Then: stage only each node's pipeline-stage shards for multi-node instances (#18 item 4), and raise staging throughput (0.76 GB/s single stream; see below). The `PYTHONPATH` switch to `~/ergo/plugin` is done.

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
7. **Not fixed (defaults must not change):** the legacy mode (neither `conda_env` nor `frameworks_module`) and the apptainer mode never export `ZE_AFFINITY_MASK`, so packed instances all use tiles 0-3. Use `frameworks_module`.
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

## 2026-12-03: independent review, fixes

A reviewer subagent read `3ee0bd2..0f92765` cold. It rendered 384 flag combinations with stubbed commands, and ran a real bcast as a one-rank MPI job. It confirmed:
- the templates, golden renders, vLLM 0.26.1 flag semantics, PALS options and staging layout;
- the `hf_token` flow.

It found eight problems; all fixed in `f97f59a`, with tests:
1. **`extra_vllm_args` regression.** Unquoted YAML numbers crashed `shlex.quote` (4096, 0.9) or rendered `0` as `''`. Main rendered both fine.
   - Items are now `str()`-ed.
   - Option items with spaces (`"--max-model-len 4096"`) are split shell-style again, as main's unquoted rendering did.
   - The golden tests could not catch this: the example config quotes its numbers.
2. **Capacity double count.** A `no_root_write` copy (e.g. a download into `{hf_home}/hub`) was counted against the first node's free space and MemAvailable, which already include it. It now counts 0.
3. **Symlinked `model_source`.** It was staged as just the link (dangling on the nodes) and sized as 0 bytes. It is now copied through the link with `--files-from` (`tar -C` follows links) and sized by its target. Verified with the real bcast.
4. **Apptainer sandbox dirs** were rejected by an `is_file()` check.
5. **Top-level model settings next to a `models:` list** were ignored silently; now reported.
6. **A plain checkpoint downloaded into its own staging target** was re-extracted over itself on the first node. It now skips the root write.
7. **`|| exit 1` made any late exception fatal**, e.g. two runs racing on the `local_runs/` latest links, which would end a healthy job. That update is now best-effort.
8. **Dirs without `config.json`** (Mistral format, GGUF) were a hard error. They are staged and served as on main again (`checkpoint_format` returns `"other"`).

**Lesson.** Golden tests prove that today's example renders identically. They don't cover other plausible inputs for the same fields (numbers, multi-word items, symlinks). Check new code paths against variants of old inputs, not just the example.

## Validation still to run (no GPU job has run this branch yet)

Exact commands and expected results are in the PR description (https://github.com/ogkdmr/Aegis/pull/7). In short, one debug job at a time from a login node, using an env whose `aegis` is this branch (`conda create -n aegis-ergo python=3.12 pip`, then `pip install -e ~/wt/aegis-ergo`):
1. `configs/ergo.yaml`: Ergo on 1 node. Expect the staging plan (312/314 GB on `/tmp` and `/dev/shm`), preflight passed with 12 tiles, `1/1 instance(s) are healthy` within 1800 s, and tool-call smoke PASS.
2. `configs/gpt_oss_module.yaml`: 3 x TP=4 gpt-oss-120b on 1 node. Expect 3/3 healthy on ports 8000–8002, masks 0-3, 4-7 and 8-11.
3. `configs/single_model.yaml` with the old conda pack: expect the preflight to fail within minutes on the torch import (MKL), and the job to end.
4. Optional: `configs/ergo_2node.yaml`, TP=4 x PP=6 over 2 nodes. Expect one endpoint on node 0, and node 1 logging the headless executor.


## 2026-12-04: first validation on Aurora: 1-node Ergo through `aegis launch`
Run with Ergo-Aurora-Deploy's `scripts/pbs_aegis_validate.sh`, which calls `aegis launch` inside a debug allocation, then that repo's `probe_api.py` and ExaForge's `vllm_probe.py smoke --expect-reasoning`.
- **Job 9158862 failed, with two bugs fixed since.**
  - (1) With `HF_TOKEN` unset, `_check_gated_models` asked the Hub about `ergo`, a served name for a local checkpoint. A compute node has no direct internet, and the query hung about 9 min before preflight. Fixed in e407dcd: local `model_source` is skipped, and `model_info` gets `timeout=10`.
  - (2) The wrapper shell had no modules, so preflight died on a bare `FileNotFoundError: mpiexec`. Fixed in 64ceb9d: `aegis launch` checks for `mpiexec` before any slow step and explains the fix. The wrapper now loads the environment.
- **Job 9158909 passed.**
  - **Staging plan:** /tmp 312.2 GB + /dev/shm 313.9 GB (of 540.3 GB each), 574.6 GB MemAvailable left of 1200.7 GB.
  - **Preflight:** passed in 14 s (python 3.12.12, torch 2.13.0a0, vLLM 0.26.1.dev0, 12 tiles).
  - **Staging:** two broadcasts, then `Linking 32 shard(s) into /tmp/Ergo`.
  - **Healthy:** 1/1 endpoint, with all 12 API probe checks and ExaForge smoke `--expect-reasoning` passing.
- **Times:**

  | Step | Staged | From Lustre (earlier jobs) |
  |---|---|---|
  | Staging, 626 GB | 822.6 s (0.76 GB/s) | — |
  | vLLM ready | 140.6 s | 560–600 s |
  | Weight load | 32.4 s | 370–418 s |

  On one node the first launch (963 s in total) is slower than loading straight from Lustre (about 560 s). Staging pays off on restarts, which are about 2.3 min to healthy, and at scale, where the broadcast is about constant in node count and every node would otherwise read 626 GB from Lustre.
- **Next:** staging throughput. The two broadcasts run one after the other with a single Lustre read stream each, so run them concurrently and/or use several reader streams per target. Then the remaining validation jobs.

## 2026-12-04: gpt-oss regression passes in module mode (job 9159053)
- `configs/gpt_oss_module.yaml` (3 × TP=4 gpt-oss-120b, `frameworks_module`), launched with Ergo-Aurora-Deploy's `scripts/pbs_aegis_validate.sh` (`SERVED=openai/gpt-oss-120b`).
- **Staging:** 130.5 GB to `/tmp/hf_home/hub` in 244.2 s (0.53 GB/s); 1071 GB MemAvailable left.
- **Preflight:** passed in 6 s.
- **Instances:** 3/3 healthy in 110.1 s, on ports 8000–8002 with masks `0,1,2,3`, `4,5,6,7`, `8,9,10,11`.
- **Smoke:** ExaForge tool-call smoke passes (streaming and not) on all three.
- So main's packing behavior is unchanged in module mode, and the 1-node Ergo path (job 9158909) works too.
- **Next:** the fail-fast check with the old conda pack, the Copilot review, then merge. After that, 2-node Ergo and faster staging.

## 2026-12-04: GitHub Copilot review of PR #7, seven fixes
Copilot left seven inline comments on PR #7. Each was valid on inspection. Each is fixed in its own commit, with a regression test that fails on the previous code; for the CLI test that only failed through argparse, this was re-checked against the previous code exported with `git archive`. The suite now has 183 tests.

1. **The token was in argv** (`60ed168`). `submit --remote` ran `qsub -v HF_TOKEN=<value>` over ssh, so the token sat in the ssh argv on both hosts and in the verbose log. It is now sent on the SSH session's stdin; the remote shell reads it into `HF_TOKEN`, and `qsub -v HF_TOKEN` passes it by name. Test: `test_hf_token.py::test_remote_submit_sends_the_token_on_stdin_only`.
2. **Healthy instances were not re-checked** (`41a268f`). Once an endpoint answered 200, its process was never looked at again, so an instance that died while others were starting was still returned as healthy. Processes are now watched until every instance is settled. Test: `test_fail_fast.py::test_instance_that_exits_after_becoming_healthy_is_not_returned`.
3. **Model-level CLI flags ignored the config's models** (`71f451c`). With `--config`, model-level flags changed only unused top-level fields. They now replace the setting on the config's model entry. With several models they are rejected: one `--model-source` cannot fit every model, and per-flag rules would surprise. This is documented in the README and `cli.md`. Tests: `test_cli_overrides.py`.
4. **Template paths were unquoted** (`1c179eb`). The served path, the served name and `HF_HUB_CACHE` are now shell-quoted. Golden renders are unchanged. Tests: `test_instance_template.py::test_paths_with_spaces_reach_vllm_as_one_argument` and `::test_hub_cache_path_is_exported_verbatim`.
5. **`model_source: .` had no name** (`3dd57dc`). It staged to `/tmp/` and extracted into `/`. Sources are now normalized with `os.path.abspath`, which keeps symlink names, and a source with no name (`/`) is refused. Tests: `test_staging.py::test_relative_model_source_is_staged_under_its_name` and `::test_model_source_without_a_name_is_refused`.
   - On the previous code the `/` test walked the whole root filesystem: the first test run hung and had to be stopped. The test now fails fast instead.
6. **The RAM check was skipped for resident weights** (`cb9f499`). It now runs whenever any copy targets a tmpfs mount, even when it adds 0 bytes. Stage dirs no longer count as targets unless something is placed on them. Tests: `test_staging.py::test_resident_weights_still_get_the_ram_headroom_check` and `::test_nothing_staged_skips_the_ram_check`.
7. **bcast ran tar through a shell** (`dcda081`). It now starts tar with `posix_spawnp` and an argv vector:
   - `mkdir -p` is done in C;
   - `--files-from` lists are read verbatim;
   - `--` ends tar's options before the source name.

   `posix_spawn`, not `fork()`, keeps popen's vfork-like behavior, which matters with the NIC memory registrations of an MPI process. Test: `test_bcast.py`, which compiles bcast and runs it as a one-rank MPI job with spaces in every path (skipped without `mpicc`). I re-checked split staging, the symlink tree and a symlinked source with the new binary, all byte-identical.

**Lessons.**
- Earlier fixes guarded inputs, but path handling was trusted at every layer between the YAML and the shell: Python string formatting, the Jinja template, C `snprintf` into `popen`. Quote or argv-ify at each boundary.
- A test of a dangerous input ("/") must not itself be able to do the dangerous thing on old code.

## 2026-12-04: Copilot conversation reviews of PR #7, seven more fixes
Besides inline comments, Copilot posts reviews as PR conversation comments: every `@copilot` mention starts its cloud agent. The 03:00Z and 03:05Z reviews listed six open items. The 03:05Z one also noted that a token in a model's `env` is serialized. All seven were valid. Each got one commit with a regression test that fails on the previous code; the suite went from 184 to 203.

1. **P1: split staging could copy a source onto itself on a secondary stage dir** (`5a14c1a`). With `model_source: /dev/shm/Ergo` and `stage_dirs: [/tmp, /dev/shm]`, the `/dev/shm` copy targeted its source without `--no-root-write` and counted its bytes again; only the primary was checked. Now every stage dir is checked. Test: `test_staging.py::test_split_staging_never_copies_a_source_onto_itself`.
2. **A top-level `startup_timeout` beat `--startup-timeout`** (`535fdbc`). The single-model synthesis copied it into the model entry, which the launch prefers. At the top level it is now always the global. This also removed a bogus "ignored setting" warning for configs with a `models` list. Test: `test_cli_overrides.py::test_cli_startup_timeout_wins_over_a_top_level_one`.
3. **A defaults YAML without `model:` lost its model settings** when `--model` named the model (`c1a0093`). Top-level model settings now always form the entry that `--model` names; an entry left without a name is an error. Tests: `test_cli_overrides.py::test_model_settings_wait_for_a_model_name_from_the_cli` and `::test_model_settings_without_any_model_name_are_an_error`.
4. **Conda capacity reserved only the archive**, while the env is unpacked next to it (`706ba2b`). The unpacked size is now measured once per archive and cached in `$XDG_CACHE_HOME/aegis`. The old vllm_oss pack: 4.85 GB unpacks to 13.75 GB (x2.84), and reading it takes 48 s. Tests: `test_staging.py::test_conda_capacity_includes_the_unpacked_env` and `::test_unpacked_size_is_measured_once_per_archive`.
5. **`frameworks_module` was interpreted as shell syntax** in `module load`, its double-quoted error message and the PBS bench line (`fcc674d`). Quoting would not have covered the double-quoted message, so the value is validated as one Lmod module name. Tests: `test_config.py::test_frameworks_module_must_be_one_module_name` and `::test_real_module_names_are_accepted`.
6. **`download_weights` without `model_source`, combined with `stage_weights: false`**, downloads to the launch node only (`c082364`). It is now a config error. Tests: `test_config.py::test_unstaged_download_into_the_node_local_cache_is_rejected` and `::test_unstaged_download_into_a_shared_model_source_is_fine`.
7. **`env: {HF_TOKEN: ...}`** was written into the generated job and instance scripts (`be09b30`). `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` in `env` are now rejected. Test: `test_hf_token.py::test_token_in_a_model_env_is_rejected`.

**Lessons.**
- Settings that exist at two levels (a global and a per-model `startup_timeout`, top-level and per-entry model fields) need one owner per level. Test the precedence with a CLI override, not just with a file.
- The `stage_dirs` self-copy guard had the same shape as an earlier fix (primary only). When fixing a class of bug, check every place it can occur.

## 2026-12-04: Copilot round 4 on PR #7, two more fixes
Copilot re-reviewed `e1afe8d`, in a 04:20Z conversation comment and inline comment 4795240455. It found two P2s; both were valid. Each got one commit with a regression test that fails on the previous code; the suite went from 203 to 218.

1. **Validation ran before the CLI flags were merged** (`9f95f29`). A file that only the flags make valid was rejected, e.g. TP=6 x PP=3 plus `--pipeline-parallel-size 2`, or a defaults file. `load_config(validate=False)` on the CLI path now validates the merged config once; library callers still get a validated config. Tests: `test_cli_overrides.py::test_cli_flags_can_fix_a_layout_the_file_alone_gets_wrong` and `::test_library_callers_of_load_config_are_still_validated`.
2. **`dtype` reached the shell unquoted**, so `'$(printf injected)'` ran (`f908247`). It is now restricted to vLLM's `ModelDType` choices (`auto half float16 bfloat16 float float32`, or null) and also shell-quoted. Tests: `test_config.py::test_dtype_must_be_one_of_vllms_choices` and `::test_vllm_dtypes_and_null_are_accepted`, plus `test_instance_template.py::test_dtype_is_shell_quoted_even_unvalidated`.

**Process.** Jobs 9159328 (running) and 9159338 (queued) validate the branch through the editable install of `~/wt/aegis-ergo`, which reads that worktree's `src/` at launch. So this round was done in a separate clone (`/tmp/aegis-ergo-scratch/round4`) and pushed from there. `~/wt/aegis-ergo` is now behind `origin/ergo-support`. Fast-forward it (`git merge --ff-only origin/ergo-support`) once both jobs have left `qstat`.

**Template audit** (every `{{ }}` in `src/aegis/templates/`, per the lesson below):
- Everything this branch added is now quoted or validated: model, served path, `HF_HUB_CACHE`, dtype, env names and values, extra args, `frameworks_module`.
- Integers and the PBS host names are safe.
- Still raw, all inherited from main:
  - the conda pack and Apptainer image basenames;
  - `hf_home` (double-quoted);
  - the PBS fields (`account`, `queue`, `walltime`, `filesystems`, `endpoints_file`, `run_dir`, `aegis_env`);
  - the model name on the bench line.

  A path with spaces breaks these; the config's author is the job's owner, so this is a robustness follow-up rather than an exposure. Not changed here.

**Lesson.** Every value rendered into a shell word needs both a whitelist (or quoting) and a test with `$(...)`. `dtype` was missed because its default was safe. Audit by searching the templates for `{{ `, not by remembering which fields are user-supplied.

## 2026-12-04: Copilot round 5 on PR #7, and the leftover values from main
Round 5 (04:37Z conversation comment) re-reviewed `6dae7cc` and reported four findings; all were valid. This round was again done in the separate clone `/tmp/aegis-ergo-scratch/round4` and pushed from there, because jobs 9159328 and 9159338 still use `~/wt/aegis-ergo`. Each fix is one commit with a regression test that fails on the previous code; the suite went from 218 to 245.

1. **P1, the `apptainer_image` basename was unquoted** (`30fe476`). It appeared in the instance script and on the PBS bench line, so `vllm$(...).sif` would run. The launcher now passes the quoted path; the template keeps the old expression for callers that don't. The PBS template uses a new `shquote` filter. `Path.name` also fixes sandbox dirs given with a trailing slash. Tests: `test_instance_template.py::test_apptainer_image_name_is_not_shell_syntax` and `::test_bench_apptainer_image_is_quoted_in_the_pbs_script`. The stub harness gained an `apptainer` stub.
2. **P1, newlines in `--files-from` names** (`e482cf7`). An entry named `"evil\n.."` split into `..`, and tar would broadcast the checkpoint's parent. Lists are now NUL-terminated bytes and bcast passes `--null`.
   - Finding: GNU tar 1.34 detects NUL lists on its own, warning "file name read contains nul character". So the bcast regression test asserts that warning is absent.
   - Tests: `test_staging.py::test_file_lists_are_nul_separated` and `test_bcast.py::test_newline_in_a_listed_name_cannot_add_entries`.
3. **P2, instances that timed out kept running** when another instance was healthy, and the heartbeat could register them later (`faacfff`). They are now terminated, and the heartbeat restarts with only the healthy endpoints on the same port. The registry's HTTP API is read-only, so I restarted the heartbeat rather than adding a network-exposed delete endpoint. Test: `test_fail_fast.py::test_instances_that_did_not_come_up_are_stopped_and_deregistered`.
4. **P2, an unstaged source on tmpfs skipped the RAM check** (`b46054c`). Such a source now records its mount with 0 bytes, which brings in the RAM-headroom check; disk-backed sources are unaffected. Tests: `test_staging.py::test_unstaged_source_in_ram_still_gets_the_headroom_check` and `::test_unstaged_source_on_disk_skips_the_headroom_check`.

The coordinator also asked for the values from main listed in the round-4 audit (`db25408`, `130da96`; tests in `test_script_values.py`):
- **PBS directives** (`account`, `queue`, `walltime`, `filesystems`) are validated, because qsub parses those lines and a newline would inject shell code.
- **PBS script paths** and the bench model are `shquote`d.
- **The conda archive path** is quoted.
- **`hf_home`** is escaped for its double quotes.
- **`port_start`, `registry_port` and `bench_num_prompts`** must be integers.

Golden renders are unchanged apart from one comment that no longer interpolates the run dir.

**Audit state.** Every value in `src/aegis/templates/` is now quoted (in Python or with `shquote`), validated, escaped for its quoting context, or an integer or system-provided host name. The embedded config sits in a quoted heredoc, and PyYAML indents continuation lines, so a value cannot end it early.

**Still to do before merge.** Fast-forward `~/wt/aegis-ergo` once jobs 9159328 and 9159338 are done. Then re-run one staging job at HEAD: the bcast changes (posix_spawn, `--null`) are tested only as one-rank jobs on a login node.

## 2026-12-04: Copilot round 6 on PR #7, two more fixes
Round 6 (04:54Z, HEAD `08a4894`) found two P2s, both in code this PR adds, and both valid. The work was again done in the separate clone, because the 2-node job 9159396 will launch from `~/wt/aegis-ergo`. Each fix is one commit with a regression test that fails on the previous code; the suite went from 245 to 250.

1. **Health probes could starve later instances** (`399c047`).
   - Before: probes ran one after another against a shared deadline that was checked before each probe. Slow probes (up to 5 s each) could use up a later endpoint's timeout, so a healthy instance was failed unprobed and then terminated.
   - Now: each cycle probes all pending endpoints concurrently (up to 32 at a time, 5 s per request), then settles them. An instance times out only after that cycle's probe has failed. Each deadline counts from the instance's own launch time.
   - Tests: `test_fail_fast.py::test_slow_probe_does_not_time_out_a_healthy_instance` and `::test_each_instance_gets_its_own_deadline_from_its_own_start`.
   - `test_timeout_still_applies_without_procs` hard-coded the old loop's calls to `monotonic()`. It now uses a clock that advances on each sleep, and it checks the exact number of cycles.
2. **Shards symlinked from outside a plain checkpoint dangled after staging** (`890eedb`).
   - Before: tar sent such links as links, and they were sized as 0 bytes.
   - Now: top-level entries that are, or contain, links resolving outside the checkpoint go into their own list copy with `tar --dereference`, a new bcast `--dereference` flag. They are sized by their targets and placed over `stage_dirs` like other shards. In-tree links stay links.
   - The new test also caught a capacity overcount. Since round 1, `tree_bytes` follows a symlink given as its root, so an in-tree link entry was sized as its target although tar sends just the link; it now counts 0.
   - HF cache trees are unchanged: their snapshot links point inside the tree.
   - I verified end to end with the real bcast: the linked shard arrives as a regular file with the target's bytes, and the in-tree alias stays a link.
   - Tests: `test_staging.py::test_shards_linked_from_outside_the_checkpoint_are_dereferenced`, `::test_linked_shards_are_placed_like_other_shards` and `test_bcast.py::test_dereference_copies_the_link_target`.

**Stopping rule (coordinator).** If the next Copilot review finds no new P1 or P2 in this PR's code, the PR is merged.

## 2026-12-04: Copilot round 7 on PR #7 (final round), five fixes and two deferred
Round 7 (05:39Z, HEAD `d2f667e`) listed nine items. By the coordinator's call this is the final round: after it, #7 merges once a final Aurora staging run at the resulting HEAD passes. Five items were fixed, in the separate clone as before, each in one commit with a regression test that fails on the previous code; the suite went from 250 to 259.

1. **P1, the bench image basename went unquoted into the ranks' inner `bash -c`** (`d1bc458`). A name like `evil;touch${IFS}MARKER;#` ran shell syntax on every rank. It is now quoted for that inner shell, and so is the conda activate path, which comes from main. Tests: `test_bench_command.py`, which runs the real inner command with stub binaries.
2. **P2, the health wait** (`8fc9537`).
   - Before: results were settled only after a whole round of probes, so a fast failure could not retry while a slow probe ran.
   - Now: each result is settled as it arrives (`concurrent.futures.wait`, `FIRST_COMPLETED`), and a failed endpoint is re-probed `poll_interval` later on its own schedule.
   - An instance turns healthy only if its process is alive at that moment, and processes are checked again before returning.
   - Tests: `test_fail_fast.py::test_fast_failures_retry_while_a_slow_probe_runs` (real time, about 1.2 s) and `::test_process_that_exits_during_its_last_probe_is_not_returned`.
3. **P2, bcast treated tar exit 1 as success** (`748574f`). On create, exit 1 means a file changed while it was read, and tar pads the gap with zeros. Any non-zero exit now aborts. This reverses the round-1 choice (`8ac210b`) to tolerate warnings. I did not add a size check after staging, because tar's own status covers this case. Test: `test_bcast.py::test_tar_exit_status_1_fails_the_broadcast`, using a stub `tar` that exits 1.
4. **P2, absolute in-tree links, and symlinked single-file sources** (`a26dcf2`).
   - Absolute links inside a plain checkpoint are now dereferenced like external ones, so the staged copy never reads from the source filesystem.
   - A `model_source` that is a symlink to a single file (e.g. a GGUF) is copied with `--dereference`.
   - Verified with the real bcast.
   - Tests: `test_staging.py::test_absolute_links_inside_the_checkpoint_are_dereferenced` and `::test_symlinked_single_file_source_is_copied_through_the_link`.
5. **P2, the docs showed Ergo with decode graphs** (`6edeb18`). `configuration.md` and the README now match `configs/ergo.yaml`: eager, with the graph settings commented and the reason (the engine hung under concurrent long contexts, Ergo-Aurora-Deploy#4). Test: `test_docs.py`, which compares the documented examples with the shipped config.

**Deferred** (the coordinator will file a follow-up issue):
- Re-staging inside an existing allocation: copies whose target already exists are charged in full against free space, and a split plan can leave old shards behind.
- The integrated benchmark: for a plain checkpoint it passes the served name (`ergo`) as the model, so the offline tokenizer lookup fails, and the model's plugin env is not forwarded to the benchmark ranks.

**Merge gate.** Fast-forward `~/wt/aegis-ergo`, then run the final staging job at this HEAD. It is the first node run of bcast's `posix_spawn`, `--null`, `--dereference` and strict tar status.

## 2026-12-04: concurrent weight staging (`stage_streams`), not yet run on a node
Branch `concurrent-staging` (worktree `~/wt/aegis-stage-par`, from main `e8704d5`). Staging 1-node Ergo took about 830 s: two broadcasts of about 312 GB, one after the other, each at 0.70 GiB/s (`bcast: Transferred 290.73 GiB in 415.36 seconds`). A broadcast is one `tar` stream reading Lustre. Reading `bcast.c` also shows why one stream is slow: rank 0 reads a whole 1 GiB chunk from tar, then writes it to the extracting tar, so its Lustre reads and tmpfs writes take turns instead of overlapping.

**What was done.** Each commit has tests; the suite went from 259 to 287 (`PYTHONPATH=~/wt/aegis-stage-par/src ~/.conda/envs/exaforge-env/bin/python -m pytest -q`; the `aegis-ergo` env has no pytest).
1. **`stage_streams`** (`828276a`): a global integer, default 1. It is validated as a positive integer and written into the job's embedded config when not 1, like `stage_dirs`.
2. **Splitting** (`f8060d0`):
   - `staging.split_copy()` splits a copy of listed entries into up to N parts by bytes: largest first, each onto the part with the fewest bytes so far, then the fewest entries. So no part is empty, even when entries weigh nothing (links).
   - Sizes come from `entry_bytes()`, the planner's own rule.
   - Whole-tree copies stay one stream.
   - A plain checkpoint for a single stage dir was copied whole, so it could never split. With `stage_streams > 1` it is now listed, through the multi-dir path; the bytes per mount are unchanged.
   - Ergo with 4 streams gives parts of 77.7-80.9 GB.
3. **Running the streams** (`846011a`):
   - Up to N broadcasts run at once, one `mpiexec` each via `Popen`, polled every 0.5 s. A free stream is refilled at once.
   - Parts start in turns, the first part of every copy and then the second. So Ergo's 4 streams fill `/tmp` and `/dev/shm` about two each, and an unsplit copy (an HF tree) starts in the first wave.
   - Each broadcast is reported as it finishes, with its rate, then the total time and the aggregate GB/s.
   - A failure names the broadcast, terminates the others (kill after 30 s), starts no more, and exits 1. Ctrl-C does the same. The links go out after every copy.
   - Concurrent `mpiexec` get stdin from `/dev/null`.
   - With N = 1 the old sequential loop runs.
4. **Docs and configs** (`596bde0`): `stage_streams: 4` in both Ergo configs, a first guess. `test_docs` now ties the documented examples to `configs/ergo.yaml`.
5. **Review fixes.** An independent review found no high-severity bugs and led to four commits:
   - `716398e`: unique labels when a dir has a plain and a dereferenced copy.
   - `9cf3c71`: a second Ctrl-C during the grace period still kills every stream. The grace-period test had not proved there was one.
   - `e1fd082`: the real-bcast test now provably overlaps four extractions, plus tests for a stream that cannot start and for resident parts.
   - `825d0f1`: a docs fix, since symlinked directory sources split too.

**Shared target dirs.** Nothing in `bcast.c` races:
- `make_dirs` tolerates `EEXIST`.
- Nothing checks for or cleans up an existing dir.
- The parts' tar members are disjoint top-level entries.
- The target dir itself is not a member, so no tar restores its metadata. Only the links tree carries it, and that runs last.

`test_bcast.py::test_concurrent_listed_copies_into_one_dir` runs four real bcasts into one new dir. A stub tar makes them extract at once (all four extracting for about 0.3 s together), and the test fails if `make_dirs` stops tolerating `EEXIST`.

**Verified on the login node.** With N = 1, a mocked run of seven plans on main and on this branch gave identical commands, MPI env, listings, stderr and return values (20 broadcasts). The new tests fail on mutated code: no cap, no grace period, no termination, links before the end, plan order, an empty part, no single-dir listing, colliding labels.

**Not verified: anything on a compute node.** That includes:
- several `mpiexec` at once in one job under PALS;
- the real throughput;
- SIGTERM reaching bcast through `mpiexec`;
- whether PALS tears down an app whose `mpiexec` was SIGKILLed.

**Next.**
1. One 1-node Ergo job sweeping `stage_streams` over 1, 2, 4 and 8. Record the wall time, the aggregate GB/s and the node's memory.
2. Put the best value into both Ergo configs, and update the docs examples (`test_docs` checks they match).

Watch for:
- **NUMA placement.** With `--cpu-bind numa`, each stream's single rank per node probably lands on the same NUMA domain, with its two tars: about 3 busy processes per stream on socket 0. Check with `--cpu-bind verbose,numa` if the rate stops scaling.
- **Memory.** Each stream holds 1 GiB per node while staging.

Follow-ups: double-buffering in `bcast.c` (one stream overlapping its read and write), and splitting HF cache trees by blob. Both are untouched here.

## 2026-12-04: concurrent staging measured on Aurora (job 9159878, 2 nodes)

**Setup.**
- `tools/pbs_stage_sweep.sh` on 2 `debug-scaling` nodes ran `tools/stage_sweep.py` with `configs/ergo.yaml`, which also has `stage_dirs: [/tmp, /dev/shm]`, at `stage_streams` 4 and then 8.
- Each run staged Ergo's 626.1 GB to both nodes, with the head node's page cache dropped first (posix_fadvise DONTNEED; "Cached" stayed at 20–45 GB, far below the checkpoint, so later runs read Lustre cold). The staged copies were deleted on both nodes afterwards.
- Then `aegis launch` with the config, at `stage_streams` 4, which was its value at the time.

| `stage_streams` | Time | Aggregate | Speed-up |
|---|---|---|---|
| 1 (earlier jobs: 9159562, 1 node; 9159761, 16 nodes) | 832 s / 884 s | 0.75 / 0.71 GB/s | 1× |
| 4 | 275.7 s | 2.27 GB/s | 3.0× |
| 8 | 191.0 s | 3.28 GB/s | 4.4× |

- **Per stream:** with 4 streams each ran at 0.57–0.61 GB/s, close to one stream alone. So Lustre and the network were far from saturated, and 8 still nearly doubled the aggregate rate over 4.
- **The launch:** it staged in 275.8 s, the instance was healthy 447.6 s after the launch started, and `/v1/models` answered from `/tmp/Ergo`. Concurrent `mpiexec` broadcasts under PALS work, both in a sweep and in `aegis launch`.
- **Not exercised:** a failing stream, and the SIGTERM paths.
- **Result:** both Ergo configs now use `stage_streams: 8`. An Ergo cold start through Aegis drops from about 16 min (830 s of staging plus about 150 s to healthy) to about 6 min. 12 or 16 streams, and double-buffering `bcast.c`, could go further; the sweep tool measures them.

## 2026-12-04: Copilot review of PR #8, seven fixes
Copilot reviewed the whole PR at `64abc2b` and posted seven findings, all valid. Each is fixed in its own commit with a regression test that fails on `64abc2b`. I checked this by running the final tests against an export of it: the 17 that fail there are those tests, plus three whose pinned commands now carry `--mode`. The suite went from 295 to 306.

1. **P1, the sweep could delete a resident source** (`40d4875`). With `model_source: /tmp/Ergo` and `stage_dirs: [/tmp]` the copy is its own target, and cleanup ran `rm -rf /tmp/Ergo` on every node. Cleanup now refuses, before staging, any path that is, holds or lies inside a copy's source (resolved).
2. **P1, cleanup could escape through a symlinked parent** (`65afa0c`). The check was lexical.
   - `refusals()` now resolves what each path deletes: its parent, keeping the name, since `rm` removes a link itself.
   - The result must lie strictly inside a resolved root.
   - The check runs on the head node before staging, and again on every node: `clean()` runs the tool with `--delete-here` under `mpiexec -ppn 1` instead of `rm -rf`. That mode imports `aegis`, so every node needs it on `PYTHONPATH`, which `pbs_stage_sweep.sh` exports and PALS forwards.
3. **P1, listed copies widened the staged dir's permissions** (`9cc82d1`).
   - A listed archive holds a dir's entries, not the dir, so `bcast` created the target `0777` less the umask: a `0700` checkpoint was staged `0755`.
   - A whole-tree copy keeps the mode. Measured with GNU tar 1.34 as a user: the source's bits less the umask, without setuid, setgid or sticky, also over an existing dir.
   - Affected: `stage_streams > 1` for one dir, and, since PR #7, every multi-dir plan and symlinked source. The final links broadcast also reset the served dir to the links tree's `0755`.
   - Now `bcast --mode OCTAL` creates or sets the target with those bits less the umask. Listed copies pass the source's mode, and the links tree gets it too.
   - **With `stage_streams: 1`, listed copies' commands now carry `--mode`**; whole-tree copies are unchanged. The next `aegis launch` recompiles bcast, since `bcast.c` is newer than the binary.
4. **P2, the RAM check ignored the broadcast buffers** (`9eaab2e`). `check_capacity` now requires `MemAvailable`, minus the data in memory and `min(stage_streams, parts)` × 1 GiB, to stay above `ram_headroom_gb`, and suggests fewer streams. A single stream's one buffer is counted too.
5. **P2, the sweep skipped the capacity check** (`9728d79`). Each run now plans and checks as `aegis launch` does, and exits with the message before staging.
6. **P2, eviction missed files under symlinked dirs** (`f5bb5c8`). `source_files` walks with `os.walk(followlinks=copy.dereference)`, visiting each dir once.
7. **P2, a relative `CONFIG` or `AEGIS_PY` was resolved after the `cd`** (`583b2dd`). Both are now made absolute against `PBS_O_WORKDIR` first.

**Not run on a node:**
- bcast's `--mode`, unit-tested with the real bcast as one-rank jobs;
- the guarded per-node delete, unit-tested locally.

The next sweep or launch exercises both.

## 2026-12-04: Copilot's final round on PR #8 (three P1s), and 16 streams on Aurora (job 9159963)
Copilot's final review at `060cedc` found three P1s in the round-1 fixes. The work was done in a new worktree, `~/wt/aegis-stage-par2`, because job 9159963 read `~/wt/aegis-stage-par`. Each fix has regression tests that fail on `060cedc`; the suite went from 306 to 321. Run against an export of `060cedc`, the 22 tests that fail are this round's 14 regression tests and the 8 whose pinned commands changed.

1. **A symlinked destination was followed** (`869fb08`). `make_dirs` accepted a stale link at a listed copy's target, and the chmod and tar went through it, e.g. widening a private 0700 dir to 0755.
   - `bcast` now opens the target with `O_DIRECTORY|O_NOFOLLOW` and refuses a symlink.
   - It sets the mode with `fchmod` on that fd, and starts tar in that very dir (`posix_spawn_file_actions_addfchdir_np`, glibc 2.29+; Aurora has 2.38). Replacing the path after the check therefore redirects neither.
   - The target's parents (the stage dir and above) are still trusted; whole-tree copies are unchanged.
2. **Read-only checkpoints failed** (`ba35ae5`). The final mode was applied before tar ran, so a 0555 checkpoint gave a dir tar could not write into. The links tree had the same problem, chmodded before its links were made.
   - `bcast --private`, which replaces `--mode`, keeps the dir 0700 while it is filled, created or existing.
   - After every part, both copies of a dir and the links, one pass on every node (`mpiexec -ppn 1 python -I -c`) gives each listed dir what a whole-tree copy would: the source's bits & 0777, less that node's umask. It uses `O_NOFOLLOW` plus `fchmod`, refuses symlinks, and on node 0 (`PALS_RANKID`) leaves a resident dir, the source itself, alone.
   - The links tree is 0700, so the served dir stays private until that pass.
   - Found while doing this: the links broadcast wrote into a first node's resident served dir, replacing the source's shards with links. It now skips the root write there.
3. **Sweep cleanup could still delete pre-existing or original data** (`80e88e5`, `bec586c`).
   - The sweep now protects every configured model's source, staged or served in place, and the resolved targets of every link a `--dereference` copy reads.
   - Before staging, it checks on every node (`--fresh-here`) that no target exists yet, so cleanup deletes only what the sweep made.

**Job 9159963** (2 nodes, `pbs_stage_sweep.sh` at `060cedc`, `STREAMS=16,8`): 16 concurrent broadcasts failed to start on the second node with `start failed on x4204c4s1b0n0: CXI alloc failed on cxi0: no LE pools available`, the same for cxi1-cxi7, and the sweep exited 1 after 6 s.
- So 16 PALS applications at once use up a node's Slingshot NIC resources, while 8 worked in job 9159878. 8 is the measured maximum on Aurora.
- The failure path itself worked: the failed part was named, the rest stopped, and the exit status was 1.
- Follow-ups:
  - `aa1ae20`: each concurrent broadcast's output now goes to `stage/<i>_<name>.log` and is shown when it ends; that error adds a hint to lower `stage_streams`.
  - `1e3ea5e`: `aegis submit` and `aegis launch` warn above 8 (a warning, since other systems differ), and `configuration.md` records the limit.

**Still needs a node run:**
- `bcast --private` with `fchdir`;
- the per-node finalize pass, and `PALS_RANKID` deciding which node keeps a resident dir;
- the sweep's per-node `--fresh-here` check;
- the hint matching the real CXI message.

All of these are tested on the login node: real bcast as one-rank jobs, and the helpers run locally.

## 2026-12-04: the final round validated on Aurora (job 9160005, 2 nodes, at 7ac7193)
- **The sweep** at `stage_streams` 8 passed every new step: the `--fresh-here` check on both nodes, `bcast --private` with its `fchdir` start, the finalize pass under PALS, and the guarded per-node delete. It staged 626.1 GB in 172.5 s (3.63 GB/s), with the page cache dropped first (21.5 GB cached).
- **Then `aegis launch`** with `configs/ergo.yaml` (8 streams): 16 broadcasts, 8 at a time, staged 626.1 GB in **153.3 s (4.08 GB/s)**, each stream at 0.39–0.46 GiB/s.
  - The links, the finalize pass and startup followed, and the instance was healthy **317.1 s** after the launch began. `/v1/models` answered from `/tmp/Ergo`.
  - Ergo's cold start through Aegis is now about 5.3 min, down from about 16 min with one stream at a time.
- **Across jobs:** 8 streams took 191.0 s (job 9159878), 172.5 s and 153.3 s. The spread comes from Lustre load and from where the nodes sit.
