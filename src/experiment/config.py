import re
from pathlib import Path

from .jsonutil import loads
from .registry import TASK_IDS
from .sandbox.client import validate_image


def read_config(path, *, smoke=False):
    # The checked-in .yaml uses JSON, a YAML 1.2 subset; no implicit YAML coercion.
    config = loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config, smoke=smoke)
    return config


def validate_config(c, resolved=False, *, smoke=False):
    t, g = c["training"], c["generation"]
    profiles = ("desktop", "rootless", "perlmutter") if smoke else ("rootless", "perlmutter")
    if c["sandbox"].get("profile", "rootless") not in profiles:
        raise ValueError("training requires the rootless sandbox profile or Perlmutter")
    tasks = c["tasks"]
    if not tasks or len(tasks) != len(set(tasks)) or not set(tasks) <= set(TASK_IDS):
        raise ValueError("tasks must be distinct known task IDs")
    if not smoke and set(tasks) != set(TASK_IDS):
        raise ValueError("this registered configuration requires all 20 tasks")
    rollouts = t["rollouts_per_visit"]
    if type(rollouts) is not int or rollouts < 2:
        raise ValueError("GRPO requires at least two rollouts per visit")
    if not smoke and rollouts != 8:
        raise ValueError("registered task visits have eight rollouts")
    for key in (
        "task_groups_per_update",
        "optimizer_updates",
        "microbatch_sequences",
        "save_every_updates",
    ):
        if type(t[key]) is not int or t[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    groups = t["task_groups_per_update"]
    if len(tasks) % groups or t["optimizer_updates"] * groups % len(tasks):
        raise ValueError(
            "task groups must divide the task count and updates must complete balanced task passes"
        )
    if groups * rollouts % t["microbatch_sequences"]:
        raise ValueError("microbatch_sequences must divide the optimizer batch")
    gpus = t.get("num_gpus", 1)
    if type(gpus) is not int or gpus not in (1, 4):
        raise ValueError("num_gpus must be 1 or 4")
    if groups * rollouts % (gpus * t["microbatch_sequences"]):
        raise ValueError("the global rollout batch must divide evenly across GPU microbatches")
    if gpus > 1 and c["sandbox"].get("workers", 8) < gpus:
        raise ValueError("each training process needs at least one grading worker")
    if "visits_per_task" in t or "gradient_accumulation_steps" in t:
        raise ValueError(
            "visits and gradient accumulation are derived; remove redundant settings"
        )
    model = c["model"]
    if model["dtype"] != "bfloat16" or type(model["enable_thinking"]) is not bool:
        raise ValueError("model requires BF16 and a boolean enable_thinking setting")
    if model["id"] == "Qwen/Qwen3-4B-Thinking-2507" and not model["enable_thinking"]:
        raise ValueError("Qwen3-4B-Thinking-2507 requires thinking mode")
    if any(
        type(g[key]) is not int or g[key] <= 0
        for key in ("max_prompt_tokens", "max_completion_tokens")
    ):
        raise ValueError("prompt and completion limits must be positive integers")
    if g["backend"] not in ("vllm_colocate", "transformers"):
        raise ValueError("unsupported generation backend")
    if (
        type(g.get("vllm_max_num_seqs", 12)) is not int
        or g.get("vllm_max_num_seqs", 12) < 1
    ):
        raise ValueError("vllm_max_num_seqs must be a positive integer")
    if (
        type(g.get("transformers_batch_size", 1)) is not int
        or g.get("transformers_batch_size", 1) < 1
    ):
        raise ValueError("transformers_batch_size must be a positive integer")
    if resolved:
        if not re.fullmatch("[0-9a-f]{40}", c["model"]["revision"]):
            raise ValueError(
                "resolve an immutable model/tokenizer commit before training"
            )
        validate_image(c["sandbox"]["image"])
    return c
