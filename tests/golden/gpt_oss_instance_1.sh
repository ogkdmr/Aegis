#!/bin/bash -l

export PYTHONNOUSERSITE=1

export HTTP_PROXY=http://proxy.alcf.anl.gov:3128
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128
export no_proxy=localhost,127.0.0.1

module load pti-gpu
module load hdf5


# Serialize conda env extraction AND unpacking across all instances on this
# node.  tar and conda-unpack both rewrite files in-place; running either
# concurrently from multiple instances corrupts shared files (e.g. tokenizer
# vocab), producing "invalid tiktoken vocab file" errors at scale.
(
  flock 9
  if [ ! -f /tmp/conda_env/.setup_complete ]; then
    mkdir -p /tmp/conda_env
    tar -xzf /tmp/vllm_oss_conda_pack_01082026.tar.gz -C /tmp/conda_env
    /tmp/conda_env/bin/conda-unpack
    touch /tmp/conda_env/.setup_complete
  fi
) 9>/tmp/conda_env.lock
set --
source /tmp/conda_env/bin/activate
export LD_LIBRARY_PATH=/tmp/conda_env/lib/python3.12/site-packages/intel_extension_for_pytorch/lib:/tmp/conda_env/lib:/tmp/conda_env/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH}:/usr/lib64
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
unset ONEAPI_DEVICE_SELECTOR
export ZE_AFFINITY_MASK="4,5,6,7"

# Pre-warm harmony/tiktoken encoding cache (serialized per node) so that
# concurrent vllm workers never race to write the same vocab file.
export TIKTOKEN_CACHE_DIR=/tmp/tiktoken_cache
(
  flock 200
  if [ ! -f /tmp/tiktoken_cache/.prewarm_complete ]; then
    mkdir -p /tmp/tiktoken_cache
    python -c "
from openai_harmony import load_harmony_encoding, HarmonyEncodingName
load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
" && touch /tmp/tiktoken_cache/.prewarm_complete
  fi
) 200>/tmp/tiktoken_prewarm.lock
export CCL_PROCESS_LAUNCHER=None
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export FI_MR_CACHE_MONITOR=userfaultfd
export TOKENIZERS_PARALLELISM=false
export OCL_ICD_SO="/opt/aurora/25.190.0/oneapi/2025.2/lib/libintelocl.so"
export OCL_ICD_FILENAMES="/opt/aurora/25.190.0/oneapi/2025.2/lib/libintelocl.so"
export VLLM_DISABLE_SINKS=1
export VLLM_CACHE_ROOT="/tmp/hf_home/vllm_cache"
export HF_DATASETS_CACHE="/tmp/hf_home"
export HF_MODULES_CACHE="/tmp/hf_home"
export HF_HUB_OFFLINE=1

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
