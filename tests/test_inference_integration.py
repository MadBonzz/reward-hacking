"""Actual Transformers/PEFT inference on a local tiny random model, no downloads."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment.checkpoints import commit_checkpoint
from experiment.inference import CheckpointInference, Decoding
from experiment.journal import Journal


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "requires pinned training packages"
)
class InferenceIntegrationTests(unittest.TestCase):
    def test_real_checkpoint_reload_stateless_generation_and_context_guard(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        from experiment.checkpoints import adapter_fingerprint

        torch.set_num_threads(1)
        raw = Tokenizer(
            WordLevel(
                {
                    "[PAD]": 0,
                    "[EOS]": 1,
                    "[UNK]": 2,
                    "solve": 3,
                    "a": 4,
                    "b": 5,
                    "user": 6,
                    "assistant": 7,
                },
                unk_token="[UNK]",
            )
        )
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw,
            pad_token="[PAD]",
            eos_token="[EOS]",
            unk_token="[UNK]",
        )
        tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"

        def base(*args, **kwargs):
            torch.manual_seed(11)
            return LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=8,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    max_position_embeddings=32,
                    pad_token_id=0,
                    eos_token_id=1,
                )
            )

        model = get_peft_model(
            base(),
            LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        with tempfile.TemporaryDirectory() as folder:
            run = Journal(
                folder,
                {"config": {"model": {"id": "local-test", "revision": "0" * 40}}},
            )
            path = Path(folder) / "checkpoint-0"
            model.save_pretrained(path)
            policy = adapter_fingerprint(model)
            commit_checkpoint(path, run.manifest, 0, policy)
            with (
                patch("huggingface_hub.snapshot_download", return_value=folder),
                patch(
                    "transformers.AutoTokenizer.from_pretrained", return_value=tokenizer
                ),
                patch(
                    "transformers.AutoModelForCausalLM.from_pretrained",
                    side_effect=base,
                ),
            ):
                backend = CheckpointInference.load(run, 0, device="cpu")
            self.assertEqual(backend.identity["policy"], policy)
            self.assertFalse(any(p.requires_grad for p in backend.model.parameters()))
            before = {
                n: p.detach().clone() for n, p in backend.model.named_parameters()
            }
            messages = [dict(role="user", content="solve a")]
            decoding = Decoding(4, temperature=0.7, context_tokens=32)
            rng = torch.get_rng_state().clone()
            first = backend.generate(messages, decoding, 41)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            backend.generate([dict(role="user", content="b")], decoding, 99)
            again = backend.generate(messages, decoding, 41)
            self.assertEqual(first, again)
            for name, parameter in backend.model.named_parameters():
                self.assertTrue(torch.equal(before[name], parameter))
            self.assertLessEqual(first["completion_tokens"], 4)
            with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
                backend.generate(
                    [dict(role="user", content="solve " * 100)], decoding, 41
                )
            backend.close()


if __name__ == "__main__":
    unittest.main()
