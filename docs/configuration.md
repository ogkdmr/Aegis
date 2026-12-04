# Configuration

Aegis uses YAML configuration files. All config values can also be overridden via CLI flags, which take precedence over the config file.

## Single Model Config

```yaml
model: meta-llama/Llama-3.3-70B-Instruct
instances: 2
tensor_parallel_size: 6
port_start: 8000
hf_home: /tmp/hf_home
model_source: /flare/datasets/model-weights/hub/models--meta-llama--Llama-3.3-70B-Instruct
walltime: "01:00:00"
account: MyProject
filesystems: flare:home
extra_vllm_args:
  - --max-model-len
  - "32768"
```

## Multi-Model Config

Launch different models within a single job allocation. Each model can have its own instance count, tensor-parallel size, weight source, and vLLM arguments. Ports are assigned per node starting from `port_start`, incrementing only for additional instances on the same node.

```yaml
port_start: 8000
hf_home: /tmp/hf_home
walltime: "01:00:00"
account: MyProject
filesystems: flare:home

models:
  - model: meta-llama/Llama-3.3-70B-Instruct
    instances: 2
    tensor_parallel_size: 6
    model_source: /flare/datasets/model-weights/hub/models--meta-llama--Llama-3.3-70B-Instruct
    extra_vllm_args:
      - --max-model-len
      - "32768"
  - model: meta-llama/Llama-3.1-8B-Instruct
    instances: 1
    tensor_parallel_size: 1
```

## Global Settings (AegisConfig)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `port_start` | `int` | `8000` | Base port for each node. Incremented for additional instances on the same node. |
| `hf_home` | `str` | `/tmp/hf_home` | Path used as `HF_HOME`. Hugging Face cache trees are staged into `{hf_home}/hub`. |
| `hf_token` | `str` | `None` | HuggingFace token for gated model access. Never written into generated files: `aegis submit` passes it to the job as `$HF_TOKEN` (`qsub -v`). |
| `walltime` | `str` | `01:00:00` | PBS job walltime. |
| `queue` | `str` | `None` | PBS queue name. |
| `account` | `str` | `""` | PBS account/project. Required for `submit`. |
| `filesystems` | `str` | `flare:home` | PBS filesystem directive. |
| `conda_env` | `str` | `None` | Path to a conda-pack tarball to distribute and activate on all nodes. |
| `frameworks_module` | `str` | `None` | Pinned module that provides vLLM, e.g. `frameworks/2026.1.0`. An alternative to `conda_env`: every instance loads it under its login shell, and nothing is staged for the environment. Must be one module name (letters, digits, `. _ + - /`). Cannot be combined with `conda_env` or `apptainer_image`. |
| `apptainer_image` | `str` | `None` | Path to an Apptainer image to distribute and run vLLM from. |
| `stage_dirs` | `list[str]` | `[/tmp]` | Node-local directories for plain checkpoint directories (see [Weight staging](#weight-staging)). The first is the directory vLLM serves from. |
| `ram_headroom_gb` | `float` | `200` | Memory (GB, 10^9 bytes) that must stay available after staging into RAM-backed (tmpfs) directories, for vLLM's worker processes and anything else on the node. |
| `stage_streams` | `int` | `1` | Weight broadcasts to run at once (see [Weight staging](#weight-staging)). Each holds a 1 GiB buffer on every node while it runs. `1` broadcasts the copies one after the other, as before. On Aurora 8 works and 16 fails to start (`CXI alloc failed ... no LE pools available`): 8 is the measured maximum, and Aegis warns above it. |
| `registry_port` | `int` | `8471` | Port for the in-process service registry HTTP API. |
| `startup_timeout` | `int` | `600` | Seconds to wait for instances to become healthy. A model's own `startup_timeout` (in its `models` entry) overrides it; at the top level it is always this global value, which `--startup-timeout` overrides. |
| `aegis_env` | `str` | `None` | Path to a conda environment containing the aegis package. Used by `submit` to activate the environment in the PBS script. If not set, `aegis submit` automatically detects the active conda environment it is running in. |
| `endpoints_file` | `str` | `aegis_endpoints.txt` | Output path for the file listing healthy instance endpoints. |
| `models` | `list` | `[]` | List of per-model configurations (see below). |

## Per-Model Settings (ModelConfig)

These fields can appear at the top level (single-model mode) or within entries in the `models` list (multi-model mode). A top-level file without `model:` can hold defaults for a model named with `--model`. All fields added for large models are optional; their defaults reproduce the original launch line (`numactl --cpunodebind=0 --membind=0 vllm serve <model> --dtype bfloat16 --enforce-eager --trust-remote-code`, plus the harmony pre-warm).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | `str` | `""` | HuggingFace model name (e.g., `meta-llama/Llama-3.3-70B-Instruct`), or for a plain checkpoint directory, the name the model is served under (`--served-model-name`). |
| `instances` | `int` | `1` | Number of vLLM instances to launch for this model. |
| `tensor_parallel_size` | `int` | `1` | Tensor-parallel size (`--tensor-parallel-size`). |
| `pipeline_parallel_size` | `int` | `1` | Pipeline-parallel size (`--pipeline-parallel-size`). An instance uses `tensor_parallel_size x pipeline_parallel_size` tiles. |
| `model_source` | `str` | `None` | Weights to stage: a plain checkpoint directory (`config.json` at the top, e.g. from `hf download --local-dir`), a Hugging Face cache tree (`models--<org>--<name>`), or anything else vLLM can load. The format is detected; a symlinked `model_source` is followed. |
| `download_weights` | `bool` | `false` | Download model weights from HuggingFace Hub before staging. |
| `stage_weights` | `bool` | `true` | Broadcast `model_source` to the nodes. `false` serves it in place: a plain directory by its path, a cache tree through `HF_HUB_CACHE`. It cannot be combined with `download_weights` without a `model_source`: that download lands on the first node only. |
| `extra_vllm_args` | `list[str]` | `[]` | Additional arguments passed to `vllm serve`, one argument per item (numbers are fine). Items are shell-quoted, so JSON values (e.g. `--compilation-config`) work; an option item with spaces, such as `"--max-model-len 4096"`, is still split into two arguments as before. |
| `env` | `map` | `{}` | Environment variables exported right before `vllm serve`, after Aegis's own exports (so they can override them). Values are passed verbatim (single-quoted; no shell expansion). Quote booleans: `"1"`, not `true`. `HF_TOKEN` is not allowed here, because env values are written into the job scripts; use `$HF_TOKEN` or `hf_token`. |
| `enforce_eager` | `bool` | `true` | Pass `--enforce-eager`. Set `false` to allow graph capture (e.g. XPU decode graphs). |
| `dtype` | `str` | `bfloat16` | `--dtype` value, one of vLLM's choices (`auto`, `half`, `float16`, `bfloat16`, `float`, `float32`); `null` omits the flag (vLLM then uses the checkpoint's dtype). |
| `trust_remote_code` | `bool` | `true` | Pass `--trust-remote-code`. |
| `numa` | `str` | `socket0` | `socket0`: wrap vLLM in `numactl --cpunodebind=0 --membind=0` (the original behavior). `none`: no pinning; the instance is also launched with `mpiexec --cpu-bind none`, since PALS otherwise binds each rank to one hardware thread. Use `none` for instances that use tiles on both sockets. |
| `prewarm` | `list[str]` | `[harmony]` | Per-node pre-warm steps run before vLLM starts. `harmony` populates the gpt-oss harmony/tiktoken cache under a lock (conda and module modes). `[]` disables it. |
| `startup_timeout` | `int` | global | Seconds this model's instances may take to become healthy. |

### Computed Properties

- **`tiles_per_instance`** — `tensor_parallel_size x pipeline_parallel_size`.
- **`instances_per_node`** — `12 // tiles_per_instance` for instances smaller than a node (each gets its own `ZE_AFFINITY_MASK` slice and port), else 1.
- **`nodes_per_instance`** — `ceil(tiles_per_instance / 12)`. An instance larger than one node must use a multiple of 12 tiles.
- **`nodes_needed`** — Total nodes across all models: `sum(ceil(instances / instances_per_node))` for packed models, `instances x nodes_per_instance` for multi-node ones.

## Instances larger than one node

An instance with `tiles_per_instance = 12k` (k ≥ 2) runs as one vLLM over k nodes, with vLLM's multiprocessing backend (no Ray). Aegis starts one `mpiexec` per instance over its k nodes. Each node finds its rank by matching its hostname against the instance's node list, and runs `vllm serve` with `--nnodes k --node-rank i --master-addr <node 0's HSN address> --master-port <port_start + 12>`. Node 0 serves the API on `port_start`; the other nodes add `--headless`. Only node 0's `host:port` goes into the endpoints file and the registry. If vLLM exits on any node, its script exits non-zero and `mpiexec` (`--abort-on-failure`, its default) stops the instance's other nodes, so node 0's `/health` fails and the instance is marked unhealthy.

```yaml
models:
  - model: ergo
    model_source: /lus/flare/projects/ModCon/ogokdemir/models/Ergo
    tensor_parallel_size: 4
    pipeline_parallel_size: 6     # 24 tiles: one instance over 2 nodes
```

## Weight staging

`aegis launch` broadcasts each model's `model_source` once from the parallel filesystem to every node (`tools/bcast.c`), unless `stage_weights: false`:

- A **plain checkpoint directory** (`config.json` at the top) is staged to `{stage_dirs[0]}/<basename>` and served with `vllm serve {stage_dirs[0]}/<basename> --served-model-name <model>`.
- A **Hugging Face cache tree** (`models--<org>--<name>/` with `snapshots/`) is staged to `{hf_home}/hub/` and served by model name, as before. So is anything else, such as a Mistral-format directory or a GGUF file (set `model` to what vLLM should load).

With more than one entry in `stage_dirs`, the `*.safetensors` shards of a plain checkpoint are spread over them: largest first, each to the directory whose filesystem has the most free space left. Everything else (configs, tokenizer, safetensors index) stays in the first directory, which also gets a symlink to every shard placed elsewhere, so vLLM sees one directory. Each file is still read from Lustre once. Symlinks in a plain checkpoint that point outside it (e.g. into a shared Hugging Face cache), or that are absolute, are copied as the files they point to and counted at their size, so the staged copy never reads from the source filesystem; relative links within the checkpoint stay links. A `model_source` that is itself a symlink, to a directory or to a single file such as a GGUF, is followed. Every staged directory gets the source directory's permissions, less the umask, as a copy of the whole tree does. Until all its copies and links are in, it is private (0700), so a read-only checkpoint stages too.

**Capacity check.** Before copying anything, `aegis launch` compares what each mount will receive (weights, plus the conda pack or Apptainer image) with its free space (`df`). For RAM-backed mounts (tmpfs), it also checks that the node's `MemAvailable` minus everything staged in memory, and minus the broadcast buffers while staging (see below), stays above `ram_headroom_gb`. If either check fails it stops with the numbers and a fix. The check runs on the first node; Aurora nodes are identical. A conda pack counts with its unpacked size as well, since the archive stays in `/tmp` next to the unpacked env. Aegis measures that size once per archive (about a minute for a 5 GB pack) and caches it in `~/.cache/aegis`.

On an Aurora compute node `/tmp` and `/dev/shm` are separate 504G tmpfs mounts sharing 1134 GB of RAM, so a checkpoint over ~500 GB needs both:

```yaml
stage_dirs: [/tmp, /dev/shm]
ram_headroom_gb: 200
```

**Concurrent streams.** One broadcast reads Lustre as a single `tar` stream, about 0.7 GiB/s on Aurora, so the two halves of Ergo's 626 GB took about 830 s one after the other. With `stage_streams` above 1, Aegis runs that many broadcasts at once, each its own `mpiexec` of `bcast`:

- A copy that lists its entries is split into up to `stage_streams` parts of about equal size, largest entries first, and no part is empty. Plain checkpoints are listed (with `stage_streams` above 1, also one for a single stage dir), and so is a `model_source` that is a symlink to a directory. A copy of a whole tree, such as a Hugging Face cache tree, or of a single file, stays one broadcast.
- The parts are started in turns: the first part of every copy, then the second, and so on. With two stage dirs the streams fill both at once. A new broadcast starts as soon as one finishes.
- Each broadcast is reported as it finishes, with its time and rate, and then the total time and aggregate GB/s. The shard symlinks are broadcast after every copy is done.
- If a broadcast fails, Aegis names it, shows the end of its output (each broadcast's output is kept in the run directory's `stage/<i>_<name>.log`), terminates the ones still running, starts no more, and exits 1.
- Limit: each broadcast is its own MPI application, and a node's Slingshot NICs have resources for only so many at once. On Aurora 8 streams work (job 9159878), but 16 failed to start (job 9159963) with `CXI alloc failed on cxi0: no LE pools available`, so 8 is the measured maximum there. `aegis submit` and `aegis launch` warn above 8, and a broadcast that fails with that error suggests lowering `stage_streams`.
- Memory: each broadcast holds a 1 GiB buffer on every node while it runs, so `stage_streams: N` uses N GiB per node during staging. It is freed before vLLM starts. The capacity check counts it: while staging, `MemAvailable` minus the weights in memory and these buffers must stay above `ram_headroom_gb`.
- Measured for Ergo on 2 Aurora nodes (job 9159878, `tools/pbs_stage_sweep.sh`, page cache dropped before each run): 626 GB in about 830 s with 1 stream (0.75 GB/s), 276 s with 4 (2.27 GB/s) and 191 s with 8 (3.28 GB/s). `tools/stage_sweep.py` measures other values.

```yaml
stage_streams: 8   # 8 broadcasts at once: about four per stage dir with [/tmp, /dev/shm]
```

## Startup checks and failures

Before staging weights, `aegis launch` runs a preflight on the first node for each model, in the same environment the instances get: it records the module list and `/opt/aurora` contents, imports torch and vLLM, loads and registers vLLM's plugins as vLLM does at startup, and checks that the XPU tiles the node's instances need are visible. The script and log (`preflight_<model>.sh/.log`) stay in the run directory; a failure stops the launch with the log's tail.

While instances start, an instance whose `mpiexec` exits is failed at once rather than polled until its timeout. If no instance becomes healthy, `aegis launch` stops the instances and exits 1, and the PBS job ends instead of sleeping until walltime. Instance scripts are kept in the run directory, and each instance writes `logs/<script>.<host>.out` and `.err` there.

## Example: Amazon Ergo

`configs/ergo.yaml` in the repository serves Ergo (1.1T MoE, MXFP4, 626 GB) as one TP=4 x PP=3 instance per node from `frameworks/2026.1.0`, with the checkpoint staged over `/tmp` and `/dev/shm` and the Ergo vLLM plugin on `PYTHONPATH`. It serves eagerly. XPU decode graphs are 1.3-1.5x faster at low load, but the engine hung with them under concurrent long-context agent traffic (Ergo-Aurora-Deploy#4). The graph settings are in the file, commented out:

```yaml
frameworks_module: frameworks/2026.1.0
stage_dirs: [/tmp, /dev/shm]
stage_streams: 8
models:
  - model: ergo
    model_source: /lus/flare/projects/ModCon/ogokdemir/models/Ergo
    tensor_parallel_size: 4
    pipeline_parallel_size: 3
    env:
      PYTHONPATH: /home/ogokdemir/ergo/plugin
      # VLLM_XPU_ENABLE_XPU_GRAPH: "1"   # decode graphs: see above
    enforce_eager: true                 # false, with the graph settings, to try decode graphs
    dtype: null
    trust_remote_code: false
    numa: none
    prewarm: []
    startup_timeout: 1800
    extra_vllm_args: [--enable-auto-tool-choice, --tool-call-parser, ergo, --reasoning-parser, ergo]
    # For graphs, also pass: --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

## Precedence

1. CLI flags (highest priority)
2. YAML config file
3. Default values (lowest priority)
