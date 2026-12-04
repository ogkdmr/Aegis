"""Configuration loading and merging for Aegis."""

import math
import re
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

import yaml


GPUS_PER_NODE = 12  # Aurora

# Concurrent weight broadcasts known to work on Aurora. Each is its own MPI
# application, and 16 at once used up the Slingshot NICs' resources (job 9159963).
STAGE_STREAMS_TESTED = 8

NUMA_MODES = ("socket0", "none")
VLLM_DTYPES = ("auto", "half", "float16", "bfloat16", "float", "float32")  # vLLM's ModelDType
PREWARM_STEPS = ("harmony",)


@dataclass
class ModelConfig:
    """Per-model settings for a single model within a job."""
    model: str = ""
    instances: int = 1
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    model_source: Optional[str] = None
    download_weights: bool = False
    # Broadcast model_source to node-local storage. False serves it in place.
    stage_weights: bool = True
    extra_vllm_args: list[str] = field(default_factory=list)

    # Launch customization. The defaults reproduce the original launch line:
    # `numactl --cpunodebind=0 --membind=0 vllm serve ... --dtype bfloat16
    # --enforce-eager --trust-remote-code`, plus the harmony pre-warm.
    env: dict[str, str] = field(default_factory=dict)
    enforce_eager: bool = True
    dtype: Optional[str] = "bfloat16"   # None omits --dtype
    trust_remote_code: bool = True
    numa: str = "socket0"               # one of NUMA_MODES
    prewarm: list[str] = field(default_factory=lambda: ["harmony"])
    startup_timeout: Optional[int] = None  # None uses the global value

    @property
    def tiles_per_instance(self) -> int:
        """GPU tiles one instance uses (tensor x pipeline parallel size)."""
        return self.tensor_parallel_size * self.pipeline_parallel_size

    @property
    def instances_per_node(self) -> int:
        """How many instances of this model fit on a single node.

        When an instance uses fewer tiles than the node has, multiple
        replicas are packed onto one node. For large models that span
        multiple nodes this is always 1.
        """
        if self.tiles_per_instance >= GPUS_PER_NODE:
            return 1
        return GPUS_PER_NODE // self.tiles_per_instance

    @property
    def nodes_per_instance(self) -> int:
        """Number of nodes each instance of this model spans (≥1)."""
        return math.ceil(self.tiles_per_instance / GPUS_PER_NODE)

    @property
    def nodes_needed(self) -> int:
        """Nodes this model's instances occupy, packed or spanning nodes."""
        if self.nodes_per_instance > 1:
            return self.instances * self.nodes_per_instance
        return math.ceil(self.instances / self.instances_per_node)


@dataclass
class AegisConfig:
    # Per-model fields kept at top level for backward compat (single-model CLI usage)
    model: str = ""
    instances: int = 1
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    model_source: Optional[str] = None
    download_weights: bool = False
    extra_vllm_args: list[str] = field(default_factory=list)

    # Global settings
    port_start: int = 8000
    hf_home: str = "/tmp/hf_home"
    hf_token: Optional[str] = None
    walltime: str = "01:00:00"
    queue: Optional[str] = None
    account: str = ""
    filesystems: str = "flare:home"
    conda_env: Optional[str] = None
    # Pinned module providing vLLM (e.g. frameworks/2026.1.0): an alternative
    # to conda_env that loads the module on every node and stages no env.
    frameworks_module: Optional[str] = None
    apptainer_image: Optional[str] = None

    # In-process service registry (HTTP API port)
    registry_port: int = 8471

    # Startup timeout (seconds) for instances to become healthy
    startup_timeout: int = 600

    # Node-local dirs for plain checkpoints. The first is the served dir; with
    # more than one, weight shards are spread over them and symlinked into it.
    stage_dirs: list[str] = field(default_factory=lambda: ["/tmp"])

    # RAM (GB) that must stay available after staging into RAM-backed dirs
    ram_headroom_gb: float = 200.0

    # Weight broadcasts run at once. With more than one, each copy of listed
    # entries is split by size into up to this many. Each holds 1 GiB per node.
    stage_streams: int = 1

    # Path to a conda environment containing the aegis package (for submit)
    aegis_env: Optional[str] = None

    # Output path for the endpoints file
    endpoints_file: str = "local_runs/aegis_endpoints.txt"

    # Benchmark settings (used when --bench is passed to aegis submit)
    bench: bool = False
    bench_num_prompts: int = 100

    # Multi-model list
    models: list[ModelConfig] = field(default_factory=list)

    @property
    def nodes_needed(self) -> int:
        """Calculate the number of nodes needed across all models.

        Each model packs instances_per_node instances onto a node, or uses
        nodes_per_instance nodes per instance for instances larger than a
        node. Example: TP=4, 96 instances → 96/3 = 32 nodes.
        """
        return sum(m.nodes_needed for m in self.models)


# Fields that live on ModelConfig (used for backward-compat conversion)
_MODEL_FIELDS = {
    "model", "instances", "tensor_parallel_size", "pipeline_parallel_size",
    "model_source", "download_weights", "extra_vllm_args",
}


def _normalize_models(config: AegisConfig) -> None:
    """Ensure config.models is populated.

    If models is already set, leave it alone.
    Otherwise, convert top-level single-model fields into a one-entry models list.
    """
    if config.models:
        return

    if config.model:
        config.models = [
            ModelConfig(
                model=config.model,
                instances=config.instances,
                tensor_parallel_size=config.tensor_parallel_size,
                pipeline_parallel_size=config.pipeline_parallel_size,
                model_source=config.model_source,
                download_weights=config.download_weights,
                extra_vllm_args=list(config.extra_vllm_args),
            )
        ]


def _env_value(key: str, value) -> str:
    """Env values are strings; YAML numbers are accepted, booleans are not."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(
            f"env value for {key} must be a string or number, got {value!r} "
            "(quote booleans, e.g. \"1\")"
        )
    return str(value)


def _parse_model(entry: dict) -> ModelConfig:
    known = {f.name for f in fields(ModelConfig)}
    unknown = sorted(set(entry) - known)
    if unknown:
        print(
            f"Warning: ignoring unknown model setting(s) for {entry.get('model')!r}: "
            + ", ".join(unknown),
            file=sys.stderr,
        )
    mc = ModelConfig(**{k: v for k, v in entry.items() if k in known})
    if isinstance(mc.env, dict):
        mc.env = {str(k): _env_value(str(k), v) for k, v in mc.env.items()}
    return mc


def validate_config(config: AegisConfig) -> None:
    """Raise ValueError for settings Aegis cannot launch correctly."""
    if config.frameworks_module and (config.conda_env or config.apptainer_image):
        raise ValueError(
            "frameworks_module is an alternative to conda_env and apptainer_image; set only one"
        )
    # It is rendered into `module load ...` in shell scripts, so allow only
    # what Lmod module names use.
    if config.frameworks_module and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._+/-]*", config.frameworks_module):
        raise ValueError(
            "frameworks_module must be one module name (letters, digits and . _ + - /), "
            f"got {config.frameworks_module!r}"
        )
    # Rendered into #PBS directives, which qsub parses: a newline or shell
    # syntax there would end the directive and run as code in the job.
    pbs_values = {
        "account": r"[A-Za-z0-9_.-]*",
        "queue": r"[A-Za-z0-9_.@-]*",
        "walltime": r"\d+(:\d{1,2}){0,2}",
        "filesystems": r"[A-Za-z0-9_.:+-]*",
    }
    for key, pattern in pbs_values.items():
        value = getattr(config, key)
        if value is not None and not re.fullmatch(pattern, str(value)):
            raise ValueError(f"{key} {value!r} is not a valid PBS value")
    # Rendered as bare words (--port, the bench's --num-prompts, the registry port).
    for key, low, high in (("port_start", 1, 65535 - GPUS_PER_NODE - 1), ("registry_port", 1, 65535),
                           ("bench_num_prompts", 1, None)):
        value = getattr(config, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < low or (high and value > high):
            raise ValueError(f"{key} must be an integer from {low}" + (f" to {high}" if high else " up")
                             + f", got {value!r}")
    dirs = config.stage_dirs
    if (not isinstance(dirs, list) or not dirs
            or not all(isinstance(d, str) and d.startswith("/") for d in dirs)):
        raise ValueError(f"stage_dirs must be a non-empty list of absolute paths, got {dirs!r}")
    config.stage_dirs = [str(Path(d)) for d in dirs]
    if len(set(config.stage_dirs)) != len(config.stage_dirs):
        raise ValueError(f"stage_dirs has duplicates: {dirs!r}")
    streams = config.stage_streams
    if isinstance(streams, bool) or not isinstance(streams, int) or streams < 1:
        raise ValueError(f"stage_streams must be a positive integer, got {streams!r}")
    for m in config.models:
        name = m.model or "<unnamed model>"
        for attr in ("instances", "tensor_parallel_size", "pipeline_parallel_size"):
            value = getattr(m, attr)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name}: {attr} must be a positive integer, got {value!r}")
        tiles = m.tiles_per_instance
        if tiles > GPUS_PER_NODE and tiles % GPUS_PER_NODE:
            raise ValueError(
                f"{name}: tensor_parallel_size x pipeline_parallel_size = {tiles} tiles. "
                f"An instance larger than one node must use a multiple of {GPUS_PER_NODE} "
                "tiles (whole nodes)."
            )
        if m.download_weights and not m.model_source and not m.stage_weights:
            raise ValueError(
                f"{name}: download_weights without model_source downloads into {config.hf_home}/hub "
                "on the first node only, and stage_weights: false would leave every other node "
                "without the weights. Keep stage_weights, or set model_source to a shared "
                "directory to download into and serve in place."
            )
        if m.dtype is not None and m.dtype not in VLLM_DTYPES:
            raise ValueError(
                f"{name}: dtype must be one of {', '.join(VLLM_DTYPES)}, or null to omit --dtype; "
                f"got {m.dtype!r}"
            )
        if m.numa not in NUMA_MODES:
            raise ValueError(f"{name}: numa must be one of {', '.join(NUMA_MODES)}, got {m.numa!r}")
        if not isinstance(m.prewarm, list) or set(m.prewarm) - set(PREWARM_STEPS):
            raise ValueError(
                f"{name}: prewarm must be a list of {', '.join(PREWARM_STEPS)} (or []), "
                f"got {m.prewarm!r}"
            )
        if not isinstance(m.extra_vllm_args, list) or any(
            isinstance(a, bool) or not isinstance(a, (str, int, float)) for a in m.extra_vllm_args
        ):
            raise ValueError(
                f"{name}: extra_vllm_args must be a list of strings or numbers, got {m.extra_vllm_args!r}"
            )
        if not isinstance(m.env, dict):
            raise ValueError(f"{name}: env must be a mapping of NAME: value, got {m.env!r}")
        for key, value in m.env.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError(f"{name}: env name {key!r} is not a valid shell variable name")
            if key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                raise ValueError(
                    f"{name}: env values are written into the job and instance scripts; pass the "
                    "token as $HF_TOKEN (or hf_token) instead, which is forwarded with qsub -v "
                    "and never written into generated files"
                )
            if not isinstance(value, str):
                raise ValueError(f"{name}: env value for {key} must be a string, got {value!r}")
        if m.startup_timeout is not None and (
            isinstance(m.startup_timeout, bool)
            or not isinstance(m.startup_timeout, int)
            or m.startup_timeout < 1
        ):
            raise ValueError(
                f"{name}: startup_timeout must be a positive number of seconds, "
                f"got {m.startup_timeout!r}"
            )


def stage_streams_warning(config: AegisConfig) -> Optional[str]:
    """A warning when more broadcasts run at once than Aurora takes, else None.

    Not an error: other systems may take more.
    """
    n = config.stage_streams
    if n <= STAGE_STREAMS_TESTED:
        return None
    return (f"stage_streams {n} runs {n} weight broadcasts at once, each its own MPI application on every "
            f"node. On Aurora {STAGE_STREAMS_TESTED} works, but 16 failed to start with \"CXI alloc failed "
            "... no LE pools available\": the Slingshot NICs ran out of resources for them. Use "
            f"{STAGE_STREAMS_TESTED} or fewer there.")


def load_config(path: str | Path, validate: bool = True) -> AegisConfig:
    """Load an AegisConfig from a YAML file.

    validate=False leaves validation to the caller: the CLI first merges
    its flags, which may complete or fix the file's settings.
    """
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f) or {}

    model_keys = {f.name for f in fields(ModelConfig)}
    global_keys = {f.name for f in fields(AegisConfig)} - {"models"}
    # Model settings that can sit at the top level. startup_timeout there is
    # the global value (which --startup-timeout overrides), not the model's.
    top_model_keys = model_keys - {"startup_timeout"}

    raw_models = data.pop("models", None)
    top_level_model = {k: v for k, v in data.items() if k in top_model_keys}
    if not raw_models and top_level_model:
        # Single-model config: the per-model settings live at the top level.
        # Without `model:` (a defaults file) the entry waits for --model.
        raw_models = [top_level_model]
    elif raw_models:
        ignored = sorted(k for k in data if k in top_model_keys)
        if ignored:
            print(
                f"Warning: ignoring top-level model setting(s) in {path} because it has a "
                f"models list (set them per model): {', '.join(ignored)}",
                file=sys.stderr,
            )

    unknown = sorted(set(data) - global_keys - model_keys)
    if unknown:
        print(f"Warning: ignoring unknown setting(s) in {path}: {', '.join(unknown)}", file=sys.stderr)

    model_configs = [_parse_model(entry) for entry in raw_models or []]
    filtered = {k: v for k, v in data.items() if k in global_keys}

    config = AegisConfig(**filtered, models=model_configs)
    _normalize_models(config)
    if validate:
        validate_config(config)
    return config


def merge_cli_args(config: AegisConfig, args) -> AegisConfig:
    """Overlay CLI arguments onto an existing config. CLI values take precedence.

    Model-level flags (--model, --instances, --tensor-parallel-size,
    --pipeline-parallel-size, --model-source, --download-weights,
    --extra-vllm-args) also replace those settings of the config's model
    entry. With several models they would be ambiguous (one --model-source
    cannot fit every model), so they are rejected there.
    """
    for f in fields(AegisConfig):
        if f.name == "models":
            continue
        cli_val = getattr(args, f.name, None)
        if cli_val is not None:
            setattr(config, f.name, cli_val)
    overrides = {
        name: getattr(args, name) for name in sorted(_MODEL_FIELDS)
        if getattr(args, name, None) is not None
    }
    if overrides and config.models:
        if len(config.models) > 1:
            flags = ", ".join("--" + name.replace("_", "-") for name in overrides)
            verb = "applies" if len(overrides) == 1 else "apply"
            raise ValueError(
                f"{flags} {verb} to a single model, but the config lists "
                f"{len(config.models)}; set it on each entry of its models list instead"
            )
        for name, value in overrides.items():
            setattr(config.models[0], name, value)
    return config


def config_to_yaml(config: AegisConfig) -> str:
    """Serialize an AegisConfig to YAML for embedding in PBS scripts.

    hf_token is never written: the job receives it as $HF_TOKEN (qsub -v).
    """
    defaults = AegisConfig()
    data: dict = {}

    # Global settings (non-model fields)
    data["port_start"] = config.port_start
    data["hf_home"] = config.hf_home
    data["walltime"] = config.walltime
    if config.queue:
        data["queue"] = config.queue
    data["account"] = config.account
    data["filesystems"] = config.filesystems
    if config.conda_env:
        data["conda_env"] = config.conda_env
    if config.frameworks_module:
        data["frameworks_module"] = config.frameworks_module
    if config.apptainer_image:
        data["apptainer_image"] = config.apptainer_image
    for name in ("registry_port", "startup_timeout", "stage_dirs", "ram_headroom_gb", "stage_streams"):
        if getattr(config, name) != getattr(defaults, name):
            data[name] = getattr(config, name)

    data["endpoints_file"] = config.endpoints_file

    # Models list: every setting that differs from its default
    default_model = ModelConfig()
    models_list = []
    for m in config.models:
        entry: dict = {"model": m.model}
        for f in fields(ModelConfig):
            value = getattr(m, f.name)
            if f.name != "model" and value != getattr(default_model, f.name):
                entry[f.name] = value
        models_list.append(entry)
    data["models"] = models_list

    return yaml.dump(data, default_flow_style=False, sort_keys=False)
