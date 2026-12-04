# Tested Models

The following models have been tested with Aegis on Aurora.

## Summary

| Model | Parameters | TP Size | Instances Tested | Max Nodes | Platform |
|-------|-----------|---------|-----------------|-----------|----------|
| Llama 3.1 8B Instruct | 8B | 1 | up to 1024 | 1024 | Aurora |
| Llama 3.3 70B Instruct | 70B | 8 | up to 1024 | 1024 | Aurora |
| OpenAI gpt-oss-120b | 120B | 8 | up to 1024 | 1024 | Aurora |
| Amazon Ergo (MXFP4) | 1.1T MoE (55B active) | 4 (x PP 3) | pending | pending | Aurora |

## Model Details

### Llama 3.1 8B Instruct

- **Model**: `meta-llama/Llama-3.1-8B-Instruct`
- **Tensor parallel size**: 1 (fits on a single GPU tile)
- **Nodes per instance**: 1
- **Tested at scale**: Up to 1024 instances on 1024 nodes

```yaml
model: meta-llama/Llama-3.1-8B-Instruct
instances: 1024
tensor_parallel_size: 1
```

### Llama 3.3 70B Instruct

- **Model**: `meta-llama/Llama-3.3-70B-Instruct`
- **Tensor parallel size**: 8
- **Nodes per instance**: 1
- **Tested at scale**: Up to 1024 instances on 1024 nodes

```yaml
model: meta-llama/Llama-3.3-70B-Instruct
instances: 1024
tensor_parallel_size: 8
model_source: /flare/datasets/model-weights/hub/models--meta-llama--Llama-3.3-70B-Instruct
extra_vllm_args:
  - --max-model-len
  - "32768"
```

### OpenAI gpt-oss-120b

- **Model**: `OpenAI/gpt-oss-120b`
- **Tensor parallel size**: 8
- **Nodes per instance**: 1
- **Tested at scale**: Up to 1024 instances on 1024 nodes

```yaml
model: OpenAI/gpt-oss-120b
instances: 1024
tensor_parallel_size: 8
```

### Amazon Ergo

- **Model**: Amazon Ergo, a 1.1T-parameter MoE (55B active) in MXFP4; a 626 GB plain checkpoint directory (65 safetensors shards), served as `ergo`
- **Layout**: TP=4 x PP=3 = 12 tiles, one instance per node; TP=4 x PP=6 spans two nodes
- **Requires**: the out-of-tree vLLM plugin from [Ergo-Aurora-Deploy](https://github.com/ogkdmr/Ergo-Aurora-Deploy) on `PYTHONPATH`, `frameworks/2026.1.0`, and `stage_dirs: [/tmp, /dev/shm]` (the checkpoint exceeds one 504G tmpfs)
- **Status**: the serving recipe passed chat, Responses and Messages API probes and headless agent tool tasks on one node (healthy after 560 s loading from Lustre). The Aegis launch path is not yet validated on Aurora.
- **Config**: `configs/ergo.yaml`, `configs/ergo_2node.yaml`

## Scalability

All three models have been tested on Aurora at scales up to **1024 nodes**. Aegis handles the orchestration of weight staging and instance launch across all nodes automatically via MPI broadcast and PBS job management.

Key observations:

- Weight staging via MPI broadcast scales efficiently to 1024 nodes
- The service registry tracks instance health across all nodes
- Port assignment is handled automatically per node, with `port_start` incrementing for additional instances on the same node
