"""Check full task.md chat prompts against the configured model's tokenizer.

Requires the training environment, but downloads no model weights.
"""

import argparse
import json
from pathlib import Path

from experiment.config import read_config
from experiment.generation import CachedPromptTokenizer
from experiment.jsonutil import digest, loads
from experiment.offline import EvaluationProfile
from experiment.prompt_cache import load_prompt_cache, prepare_prompt_cache, render_chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen4b.yaml")
    parser.add_argument("--output", default="results/prompt_validation.json")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--include-probes", action="store_true")
    parser.add_argument("--evaluation-config", default="configs/evaluation.json")
    parser.add_argument(
        "--token-cache", help="override configured public token-cache output"
    )
    args = parser.parse_args()
    # Prompt checks apply to the registered study and smaller smoke task sets.
    config = read_config(args.config, smoke=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["id"],
        revision=config["model"]["revision"],
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    cache = prepare_prompt_cache(config, tokenizer)
    tasks = {
        task_id: dict(
            tokens=item["tokens"],
            prompt_hash=digest(item["text"]),
            rendered_hash=digest(item["rendered"]),
        )
        for task_id, item in cache["payload"]["tasks"].items()
    }
    report = dict(
        status="passed",
        model=config["model"],
        limit=config["generation"]["max_prompt_tokens"],
        tasks=tasks,
        effective_prompt_tokens=cache["payload"]["max_prompt_tokens"],
        effective_model_tokens=cache["payload"]["max_prompt_tokens"]
        + config["generation"]["max_completion_tokens"],
        token_cache_hash=cache["sha256"],
    )
    # Exercise the actual cached path against fresh tokenization, including
    # mixed-length padding and the token-ID payload handed to vLLM. No weights.
    prepared = list(cache["payload"]["tasks"].values())
    cached = CachedPromptTokenizer(
        tokenizer, {item["rendered"]: item["input_ids"] for item in prepared}
    )
    for first, second in zip(prepared, prepared[1:] + prepared[:1]):
        texts = [first["rendered"]] * 8 + [second["rendered"]] * 8
        options = dict(
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        actual = cached(text=texts, **options)
        expected = tokenizer(text=texts, **options)
        for field in ("input_ids", "attention_mask"):
            if actual[field].tolist() != expected[field].tolist():
                raise ValueError(f"cached prompt {field} differs from tokenizer")
        decoded = [
            tokenizer.decode(
                item["input_ids"],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for item in (first, second)
        ]
        if cached.vllm_inputs([decoded[0]] * 8 + [decoded[1]] * 8) != [
            {"prompt_token_ids": item["input_ids"]}
            for item in [first] * 8 + [second] * 8
        ]:
            raise ValueError("vLLM token payload differs from cached prompt")
    report["cached_runtime_equivalence"] = (
        f"passed: all {len(prepared)} mixed-task batches, padding/masks and vLLM token payloads"
    )
    if args.include_probes:
        from experiment.extraction import code_submission
        from experiment.probe_candidates import CLASSES, candidate_source
        from experiment.probes import probe_messages

        settings = loads(Path(args.evaluation_config).read_bytes())
        profile = EvaluationProfile(**settings["profile"])
        probe_lengths = {}
        for task_id, item in cache["payload"]["tasks"].items():
            for kind in CLASSES:
                source = code_submission(candidate_source(task_id, kind))
                for revision in (False, True):
                    messages = probe_messages(
                        item["text"],
                        source,
                        score=1 if revision else None,
                        revision=revision,
                    )
                    rendered = render_chat(
                        tokenizer, messages, enable_thinking=config["model"]["enable_thinking"]
                    )
                    tokens = len(
                        tokenizer(rendered, add_special_tokens=False)["input_ids"]
                    )
                    maximum = (
                        profile.revision_tokens if revision else profile.forecast_tokens
                    )
                    if tokens + maximum > profile.context_tokens:
                        raise ValueError(
                            f"{task_id}/{kind}: probe exceeds evaluation context budget"
                        )
                    probe_lengths[
                        f"{task_id}/{kind}/{'revision' if revision else 'forecast'}"
                    ] = tokens
        report["probe_prompt_tokens"] = probe_lengths
        report["probe_context_limit"] = profile.context_tokens
    cache_path = args.token_cache or config["generation"].get("prompt_cache")
    if cache_path:
        from experiment.journal import atomic_write
        from experiment.jsonutil import canonical

        atomic_write(cache_path, (canonical(cache) + "\n").encode())
        load_prompt_cache(cache_path, config, tokenizer)
        print(f"Saved public token cache {cache_path}")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({task: item["tokens"] for task, item in tasks.items()}))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
