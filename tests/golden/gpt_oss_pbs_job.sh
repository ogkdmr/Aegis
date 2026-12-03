#!/bin/bash -l
#PBS -N aegis
#PBS -l walltime=01:00:00
#PBS -l select=1
#PBS -l filesystems=flare:home
#PBS -A ModCon
#PBS -q debug
#PBS -j oe

cd "$PBS_O_WORKDIR"
mkdir -p /home/user/local_runs/20260101_000000


module load miniforge3
eval "$(conda shell.bash hook)"
conda activate /lus/flare/projects/FoundEpidem/ogokdemir/miniforge3/envs/aegis-env

export TMPDIR=/tmp

if ! command -v aegis &>/dev/null; then
    echo "Error: 'aegis' command not found in the job environment." >&2
    echo "Add 'aegis_env: /path/to/conda/env' to your config YAML to specify a conda environment containing aegis." >&2
    exit 1
fi

export HTTP_PROXY=http://proxy.alcf.anl.gov:3128
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128
export no_proxy=localhost,127.0.0.1

NNODES=$(cat $PBS_NODEFILE | uniq | wc -l)

if [ -z "${HF_TOKEN:-}" ]; then
    echo "Warning: HF_TOKEN not set. Gated models will fail to load." >&2
fi

# --- WRITE CONFIG AND LAUNCH INSTANCES ---
cat > /home/user/local_runs/20260101_000000/.aegis_config.yaml << 'AEGIS_CONFIG_EOF'
port_start: 8000
hf_home: /tmp/hf_home
walltime: 01:00:00
queue: debug
account: ModCon
filesystems: flare:home
conda_env: /home/ogokdemir/Aegis/assets/condapacks/vllm_oss_conda_pack_01082026.tar.gz
endpoints_file: /home/ogokdemir/Aegis/hostfiles/endpoints.txt
models:
- model: openai/gpt-oss-20b
  instances: 2
  tensor_parallel_size: 4
  model_source: /flare/datasets/model-weights/hub/models--openai--gpt-oss-20b
  download_weights: true
  extra_vllm_args:
  - --max-model-len
  - '4096'
AEGIS_CONFIG_EOF

aegis launch --config /home/user/local_runs/20260101_000000/.aegis_config.yaml


echo "Running benchmark..."
bench_args=(
    --model openai/gpt-oss-20b
    --num-prompts 100
    --endpoints-file /home/ogokdemir/Aegis/hostfiles/endpoints.txt

    --conda-env /tmp/conda_env


)
aegis bench "${bench_args[@]}"
echo "Benchmark complete. Exiting."

