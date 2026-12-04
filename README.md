# Aegis: HPC LLM Instance Launcher

Aegis automates launching configurable numbers of vLLM inference instances on HPC clusters. It handles PBS job generation, model weight staging via MPI broadcast, and per-instance orchestration.

Currently targets **Aurora** (PBS). Frontier/Slurm support planned.

## Installation

```bash
pip install .
```

For development:

```bash
pip install -e .
```

### Installing in a conda environment

Create a standalone conda environment for Aegis:

```bash
conda create -n aegis python=3.11 -y
conda activate aegis
pip install .
```

Aegis is a launcher — it does not require vLLM itself. vLLM only needs to be available on the compute nodes, either via a system module (e.g., `module load frameworks` on Aurora) or a separate conda environment distributed with `--conda-env`. See [Staging a conda environment](#staging-a-conda-environment) below.

## Usage

### Submit a PBS job

Generate and submit a batch job to the PBS queue:

```bash
aegis submit --config config.yaml
```

Preview the generated PBS script without submitting:

```bash
aegis submit --config config.yaml --dry-run
```

### Launch inside an existing allocation

If you already have a PBS allocation (e.g., via `qsub -I`), launch instances directly:

```bash
aegis launch --config config.yaml
```

### CLI flags

All config values can be overridden via CLI flags. CLI flags take precedence over the config file.

Model-level flags (`--model`, `--instances`, `--tensor-parallel-size`, `--pipeline-parallel-size`, `--model-source`, `--download-weights`, `--extra-vllm-args`) replace those settings of the config's model entry, e.g. `--config configs/ergo.yaml --pipeline-parallel-size 6` turns the one-node Ergo instance into a two-node one. With several models in the config they are rejected, since one value cannot fit every model; set them per entry in the `models` list instead.

```bash
aegis submit \
    --model meta-llama/Llama-3.3-70B-Instruct \
    --instances 2 \
    --tensor-parallel-size 6 \
    --account MyProject \
    --walltime 01:00:00 \
    --model-source /flare/datasets/model-weights/hub/models--meta-llama--Llama-3.3-70B-Instruct \
    --dry-run
```

## Example Config (YAML)

### Single model

```yaml
model: meta-llama/Llama-3.3-70B-Instruct
instances: 2
tensor_parallel_size: 6
port_start: 8000
hf_home: /tmp/hf_home
model_source: /flare/datasets/model-weights/hub/models--meta-llama--Llama-3.3-70B-Instruct
walltime: "01:00:00"
account: MyProject
queue: debug
filesystems: flare:home
extra_vllm_args:
  - --max-model-len
  - "32768"
```

### Multiple models

Launch different models within a single job allocation. Each model can have its own instance count, tensor-parallel size, weight source, and vLLM arguments. Ports are assigned per node starting from `port_start`, incrementing only for additional instances on the same node (e.g., two instances on node1 get 8000–8001, one instance on node2 gets 8000).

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

### Staging a conda environment

To distribute a custom conda environment (e.g., one containing vLLM) to all compute nodes, create a [conda-pack](https://conda.github.io/conda-pack/) tarball and pass it via `--conda-env`:

```bash
# Create the tarball from an existing conda environment
conda pack -n my_vllm_env -o my_vllm_env.tar.gz
```

Then reference it in your config file:

```yaml
model: meta-llama/Llama-3.3-70B-Instruct
instances: 2
tensor_parallel_size: 6
conda_env: /path/to/my_vllm_env.tar.gz
walltime: "01:00:00"
account: MyProject
filesystems: flare:home
```

Or pass it as a CLI flag:

```bash
aegis submit --config config.yaml --conda-env /path/to/my_vllm_env.tar.gz
```

Aegis will broadcast the tarball to all nodes and activate the environment before launching vLLM instances.

### Pinning the frameworks module

Instead of a conda pack, pin ALCF's module that ships vLLM for the current Aurora stack. Every instance loads it; nothing is staged for the environment:

```yaml
frameworks_module: frameworks/2026.1.0
```

### Large models: Amazon Ergo

Instances may use pipeline parallelism (`tiles = tensor_parallel_size x pipeline_parallel_size`) and span several nodes (a multiple of 12 tiles, run with vLLM's multiprocessing backend). `model_source` may be a plain checkpoint directory, which is staged to node-local storage and served by path. Per-model settings control the environment and the serve flags. [`configs/ergo.yaml`](configs/ergo.yaml) serves the 626 GB Ergo checkpoint as one TP=4 x PP=3 instance per node:

```yaml
frameworks_module: frameworks/2026.1.0
stage_dirs: [/tmp, /dev/shm]       # 626 GB > one 504G tmpfs: spread the shards over both
stage_streams: 8                   # broadcast 8 parts at once: 626 GB in 191 s (1 GiB per node each)
models:
  - model: ergo                    # served model name
    model_source: /lus/flare/projects/ModCon/ogokdemir/models/Ergo   # plain checkpoint dir
    tensor_parallel_size: 4
    pipeline_parallel_size: 3      # 12 tiles: one instance per node
    env: {PYTHONPATH: /home/ogokdemir/ergo/plugin}
    enforce_eager: true            # decode graphs hang under concurrent long contexts (Ergo-Aurora-Deploy#4)
    dtype: null                    # omit --dtype
    trust_remote_code: false
    numa: none                     # no socket-0 pinning for a 12-tile instance
    prewarm: []                    # the harmony pre-warm is for gpt-oss
    startup_timeout: 1800
    extra_vllm_args: [--enable-auto-tool-choice, --tool-call-parser, ergo, --reasoning-parser, ergo]
```

With `pipeline_parallel_size: 6` the same model runs as one instance over two nodes ([`configs/ergo_2node.yaml`](configs/ergo_2node.yaml)). All new settings are optional and default to the previous behavior. See [Configuration](docs/configuration.md) for every field, the weight-staging rules and the capacity check.

### Failing fast

Before staging weights, `aegis launch` checks node capacity and runs a preflight on one node (torch, vLLM and plugin imports, XPU tile count, module list). While instances start, one whose process exits is failed at once. If none becomes healthy, the launch stops the instances and exits 1, and the PBS job ends instead of sleeping until walltime. Instance scripts and logs are kept in the run directory.

## Architecture

```
src/aegis/
├── cli.py              # CLI entry point (argparse)
├── config.py           # Config file loading + merging with CLI args
├── scheduler.py        # PBS job generation and submission
├── launcher.py         # Core orchestration: stage weights, launch instances
├── staging.py          # Where weights are staged on each node, and whether they fit
└── templates/
    ├── pbs_job.sh.j2   # Jinja2 template for PBS batch script
    ├── instance.sh.j2  # Jinja2 template for per-node vLLM launch script
    └── preflight.sh.j2 # One-node environment check (extends instance.sh.j2)
```

### How it works

1. **`aegis submit`** renders a PBS batch script from a Jinja2 template and submits it via `qsub`. The generated job script calls `aegis launch` inside the allocation.
2. **`aegis launch`** runs inside a PBS allocation. It checks that the weights fit the nodes, checks the environment on one node, stages the model weights to node-local storage using the MPI broadcast tool (`tools/bcast.c`), then launches one `vllm serve` per instance (one `mpiexec` per instance, over all of its nodes) and waits for `/health`.

## Engineering journal

[`docs/JOURNAL.md`](docs/JOURNAL.md) records the current status, how to resume work, and a dated log of what was tried, measured and learned.

## Platform Documentation

Reference documentation for manual setup on each platform:

- [Aurora](docs/Aurora/README.md) — Intel Data Center GPU Max, PBS
- [Frontier](docs/Frontier/README.md) — AMD Instinct MI250X, Slurm

## Tools

- **`tools/bcast.c`** — MPI-based tool for efficiently broadcasting model weights to all compute nodes via `tar` streaming. `--files-from LIST` sends only the listed entries of the source, and `--private` keeps the target dir private while it is filled (Aegis then gives it the source's permissions).
