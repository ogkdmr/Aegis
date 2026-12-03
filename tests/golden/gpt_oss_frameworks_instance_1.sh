#!/bin/bash -l

export PYTHONNOUSERSITE=1

export HTTP_PROXY=http://proxy.alcf.anl.gov:3128
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128
export no_proxy=localhost,127.0.0.1

module load pti-gpu
module load hdf5


module load frameworks
export CCL_PROCESS_LAUNCHER=torchrun

export TMPDIR=/tmp
export VLLM_HOST_IP=$(getent hosts $(hostname).hsn.cm.aurora.alcf.anl.gov | awk '{ print $1 }' | tr ' ' '\n' | sort | head -n 1)

if [ -z "${HF_TOKEN:-}" ]; then
    echo "Warning: HF_TOKEN not set. Gated models will fail to load." >&2
fi
export HF_HOME="/tmp/hf_home"

numactl --cpunodebind=0 --membind=0 vllm serve openai/gpt-oss-20b \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --port 8001 \
    --enforce-eager \
    --distributed-executor-backend mp \
    --trust-remote-code \
    --max-model-len \
    4096 \


exit 0
