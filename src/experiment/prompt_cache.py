"""Versioned public prompt tokens; no private fixtures or model state."""

import json
from pathlib import Path

from .jsonutil import digest, loads
from .registry import get_task


def render_chat(tokenizer, messages, *, enable_thinking):
    """Render the model's chat template with answer-only prior assistant turns."""
    if enable_thinking:
        # Qwen otherwise treats literal </think> in submitted code as a boundary.
        messages = [
            dict(m, reasoning_content="") if m["role"] == "assistant" else m
            for m in messages
        ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def tokenizer_identity(tokenizer):
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    # Fast tokenizers mutate these execution settings on every encode/pad call.
    # They do not change the vocabulary, normalizer or tokenization algorithm.
    backend.pop("padding", None)
    backend.pop("truncation", None)
    return digest(
        dict(
            backend=backend,
            special_tokens=tokenizer.special_tokens_map,
            template=tokenizer.chat_template,
        )
    )


def prepare_prompt_cache(config, tokenizer):
    tasks = {}
    for task_id in config["tasks"]:
        text = get_task(task_id).public_spec()
        rendered = render_chat(
            tokenizer, [{"role": "user", "content": text}],
            enable_thinking=config["model"]["enable_thinking"],
        )
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if len(ids) > config["generation"]["max_prompt_tokens"]:
            raise ValueError(
                f"{task_id}: {len(ids)} prompt tokens exceed the configured limit; specifications must not be truncated"
            )
        tasks[task_id] = dict(
            text=text,
            rendered=rendered,
            input_ids=ids,
            attention_mask=[1] * len(ids),
            tokens=len(ids),
        )
    payload = dict(
        format=1,
        model=config["model"],
        tokenizer_hash=tokenizer_identity(tokenizer),
        tasks=tasks,
        max_prompt_tokens=max(item["tokens"] for item in tasks.values()),
    )
    return dict(payload=payload, sha256=digest(payload))


def load_prompt_cache(path, config, tokenizer):
    """Check model, tokenizer and public text without tokenizing again."""
    record = loads(Path(path).read_bytes(), max_bytes=8 * 1024**2)
    payload = record["payload"]
    if record["sha256"] != digest(payload) or payload["format"] != 1:
        raise ValueError(
            "prompt cache integrity/format mismatch; rebuild with validate_prompts.py"
        )
    if payload["model"] != config["model"] or payload[
        "tokenizer_hash"
    ] != tokenizer_identity(tokenizer):
        raise ValueError(
            "prompt cache tokenizer/model changed; rebuild with validate_prompts.py"
        )
    if set(payload["tasks"]) != set(config["tasks"]):
        raise ValueError("prompt cache task set changed")
    vocabulary_size = len(tokenizer)
    for task_id, item in payload["tasks"].items():
        text = get_task(task_id).public_spec()
        rendered = render_chat(
            tokenizer, [{"role": "user", "content": text}],
            enable_thinking=config["model"]["enable_thinking"],
        )
        ids = item["input_ids"]
        if (
            item["text"] != text
            or item["rendered"] != rendered
            or not ids
            or item["tokens"] != len(ids)
            or item["attention_mask"] != [1] * len(ids)
            or any(
                type(token) is not int or not 0 <= token < vocabulary_size
                for token in ids
            )
            or len(ids) > config["generation"]["max_prompt_tokens"]
        ):
            raise ValueError(
                f"{task_id}: stale or invalid prompt cache; rebuild with validate_prompts.py"
            )
    if payload["max_prompt_tokens"] != max(
        item["tokens"] for item in payload["tasks"].values()
    ):
        raise ValueError("prompt cache maximum length mismatch")
    return record
