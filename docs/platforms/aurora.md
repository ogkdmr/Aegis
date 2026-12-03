# Aurora

Aurora is an Intel Data Center GPU Max (Ponte Vecchio) system at the Argonne Leadership Computing Facility, managed with PBS.

## Example Config

Serve Llama 3.3 70B on Aurora with tensor parallelism across 8 GPU tiles:

```yaml
model: meta-llama/Llama-3.3-70B-Instruct
instances: 2
tensor_parallel_size: 8
model_source: /flare/datasets/model-weights/hub/models--meta-llama--Llama-3.3-70B-Instruct
walltime: "01:00:00"
account: MyProject
filesystems: flare:home
extra_vllm_args:
  - --max-model-len
  - "32768"
```

## Submitting Jobs

Submit from an Aurora login node:

```bash
aegis submit --config config.yaml
```

Submit from your laptop via SSH:

```bash
aegis submit --config config.yaml --remote user@aurora.alcf.anl.gov
```

Submit and wait for endpoints to be ready:

```bash
aegis submit --config config.yaml --wait
```

These flags can be combined — see [CLI Reference](../cli.md) for the full list.

## vLLM Availability

vLLM is pre-installed on Aurora compute nodes in ALCF's `frameworks` module. Aurora's software stack changes often (the `25.190.0` stack was removed in late 2026), so pin the module in the config:

```yaml
frameworks_module: frameworks/2026.1.0   # vLLM 0.26.1.dev XPU, torch 2.13 XPU
```

Every instance then runs `module load frameworks/2026.1.0` under its login shell; nothing is staged for the environment. On top of the module Aegis sets `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, unsets `ONEAPI_DEVICE_SELECTOR`, exports each instance's `ZE_AFFINITY_MASK`, replaces the module's `CCL_PROCESS_LAUNCHER=pmix` with `None` (vLLM's multiprocessing backend), and gives each instance its own `VLLM_CACHE_ROOT`. Without `frameworks_module` or `conda_env`, instances load the unpinned default `frameworks` module, as before.

Alternatively, distribute a custom environment with the `--conda-env` option (see [Getting Started](../getting-started.md#staging-a-conda-environment)). It must match the current stack: a pack built for a removed stack fails to import torch (e.g. missing MKL). The launch preflight catches this on one node within minutes and records the module list and `/opt/aurora` contents in the run directory.

## Node-local storage and memory

Measured on a compute node (Dec 2026): `/tmp` and `/dev/shm` are separate tmpfs mounts of 504G each (`size=527624644k`), backed by the same 1134 GB of RAM (about 1064 GB free at job start). A checkpoint larger than about 500 GB fits only when spread over both:

```yaml
stage_dirs: [/tmp, /dev/shm]   # shards spread over both, symlinked into /tmp/<name>
ram_headroom_gb: 200           # memory left for vLLM's workers and co-located processes
```

Aegis checks both limits (per-mount free space and `MemAvailable`) before staging, and stops with the numbers if the weights do not fit. `/dev/shm` is mounted `noexec`, which is fine for weights.

## CPU binding

PALS `mpiexec` binds each rank to one hardware thread by default. With `numa: socket0` (the default), the instance script's `numactl --cpunodebind=0 --membind=0` widens that to socket 0. With `numa: none`, Aegis launches the instance with `mpiexec --cpu-bind none` and no `numactl`. Use it for instances whose tiles span both sockets (tiles 0-5 sit on socket 0, 6-11 on socket 1), such as 12-tile instances.

## Large models: pipeline parallelism and multi-node instances

An instance uses `tensor_parallel_size x pipeline_parallel_size` tiles. Up to 12 tiles fit on one node. Larger instances must use whole nodes (a multiple of 12 tiles) and run as one vLLM over several nodes with vLLM's multiprocessing backend: node 0 serves the API, the other nodes run headless workers, and node 0's high-speed-network address is the `torch.distributed` master. See [Configuration](../configuration.md#instances-larger-than-one-node).

Amazon Ergo (1.1T MoE, MXFP4, 626 GB) runs as TP=4 x PP=3 on one node, or TP=4 x PP=6 over two nodes: see `configs/ergo.yaml` and `configs/ergo_2node.yaml`. It needs the out-of-tree vLLM plugin from [Ergo-Aurora-Deploy](https://github.com/ogkdmr/Ergo-Aurora-Deploy) on `PYTHONPATH`, which the config sets through `env`.

## Frameworks Module Workaround

The `frameworks` module on Aurora has a bug that crashes vLLM during model inspection for certain architectures. Aegis automatically runs `tools/vllm_build_all_modelinfo_caches.py` on every node before launching a model to pre-populate vLLM's model-info caches and avoid this codepath. No user action is required.

## MPI Broadcast Example

`examples/broadcast_mpi.py` demonstrates large-scale inference using MPI for co-located HTTP requests. Each MPI rank runs on the same node as its vLLM server and makes a single request to `localhost:{port}`, avoiding the file-descriptor and connection limits of async approaches:

```bash
python examples/broadcast_mpi.py \
    --registry-url http://node01:8471 \
    --prompt "Answer yes or no: is the sky blue?" \
    --model meta-llama/Llama-3.1-70B-Instruct
```

The script launches one MPI rank per healthy instance discovered from the registry, gathers all responses, and prints majority-vote and concatenated results.
