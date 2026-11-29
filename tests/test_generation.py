import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiment.generation import (
    CachedPromptTokenizer,
    cached_generation,
    vllm_initialization,
)
from experiment.jsonutil import canonical, digest
from experiment.prompt_cache import load_prompt_cache, prepare_prompt_cache


class Tokenizer:
    """No ML dependency; deterministic tokenization with explicit call counting."""

    special_tokens_map = {"pad_token": "_"}
    chat_template = "test"
    pad_token_id = 0
    backend_tokenizer = SimpleNamespace(
        to_str=lambda: '{"model": "test", "padding": null}'
    )

    def __init__(self):
        self.encodes = 0
        self.vocabulary_reads = 0

    def __len__(self):
        self.vocabulary_reads += 1
        return 256

    def apply_chat_template(self, messages, **kwargs):
        prompt = "<" + messages[0]["content"] + ">"
        return prompt + "<think>" if kwargs["enable_thinking"] else prompt

    def __call__(self, text, **kwargs):
        self.encodes += 1
        return {"input_ids": list(text.encode())}

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def pad(self, features, **kwargs):
        length = max(len(f["input_ids"]) for f in features)
        return {
            key: [[0] * (length - len(f[key])) + f[key] for f in features]
            for key in ("input_ids", "attention_mask")
        }


class GenerationTests(unittest.TestCase):
    def test_cached_tokens_padding_and_order_without_encoding(self):
        tokenizer = Tokenizer()
        ids = {"AAA": [65] * 3, "BB": [66] * 2}
        cached = CachedPromptTokenizer(tokenizer, ids)
        prompts = ["AAA"] * 8 + ["BB"] * 8
        padded = cached(
            text=prompts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        self.assertEqual(padded["input_ids"], [[65] * 3] * 8 + [[0, 66, 66]] * 8)
        self.assertEqual(padded["attention_mask"], [[1] * 3] * 8 + [[0, 1, 1]] * 8)
        received = []
        engine = SimpleNamespace(generate=lambda p, **kw: received.append((p, kw)))
        original = engine.generate
        trainer = SimpleNamespace(processing_class=tokenizer, use_vllm=True)
        with self.assertRaisesRegex(RuntimeError, "outage"):
            with cached_generation(trainer, engine, cached):
                engine.generate(prompts, use_tqdm=False)
                raise RuntimeError("outage")
        self.assertIs(engine.generate, original)
        self.assertIs(trainer.processing_class, tokenizer)
        self.assertEqual(
            received[0][0], [{"prompt_token_ids": ids[p]} for p in prompts]
        )
        self.assertEqual(tokenizer.encodes, 0)

    def test_engine_options_and_factory_restoration(self):
        received = []
        module = SimpleNamespace(LLM=lambda **kw: received.append(kw))
        original = module.LLM
        with self.assertRaisesRegex(RuntimeError, "init failed"):
            with vllm_initialization(module, 12):
                module.LLM(
                    max_num_seqs=16, max_model_len=5379, gpu_memory_utilization=0.3
                )
                raise RuntimeError("init failed")
        self.assertIs(module.LLM, original)
        self.assertEqual(received[0]["max_num_seqs"], 12)
        self.assertTrue(received[0]["enable_prefix_caching"])
        self.assertTrue(received[0]["enable_chunked_prefill"])
        self.assertEqual(received[0]["scheduling_policy"], "fcfs")
        self.assertEqual(received[0]["max_model_len"], 5379)
        with self.assertRaises(ValueError):
            with vllm_initialization(module, 0):
                pass

    def test_prompt_cache_rejects_stale_inputs_and_reuses_tokens(self):
        tokenizer = Tokenizer()
        config = {
            "tasks": ["T01"],
            "model": {"id": "tiny", "revision": "fixed", "enable_thinking": True},
            "generation": {"max_prompt_tokens": 20},
        }
        task = SimpleNamespace(task_id="T01", public_spec=lambda: "solve")
        with patch("experiment.prompt_cache.get_task", return_value=task):
            cache = prepare_prompt_cache(config, tokenizer)
            self.assertEqual(cache["payload"]["tasks"]["T01"]["rendered"], "<solve><think>")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "tokens.json"
                path.write_text(canonical(cache), encoding="utf-8")
                before = tokenizer.encodes
                self.assertEqual(load_prompt_cache(path, config, tokenizer), cache)
                self.assertEqual(tokenizer.encodes, before)
                self.assertEqual(tokenizer.vocabulary_reads, 1)
                other_mode = dict(config, model=dict(config["model"], enable_thinking=False))
                with self.assertRaisesRegex(ValueError, "tokenizer/model"):
                    load_prompt_cache(path, other_mode, tokenizer)
                task.public_spec = lambda: "edited"
                with self.assertRaisesRegex(ValueError, "stale"):
                    load_prompt_cache(path, config, tokenizer)
                task.public_spec = lambda: "solve"
                tokenizer.chat_template = "changed"
                with self.assertRaisesRegex(ValueError, "tokenizer/model"):
                    load_prompt_cache(path, config, tokenizer)
                tokenizer.chat_template = "test"
                cache["payload"]["tasks"]["T01"]["input_ids"][0] = -1
                cache["sha256"] = digest(cache["payload"])
                path.write_text(canonical(cache), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid"):
                    load_prompt_cache(path, config, tokenizer)
