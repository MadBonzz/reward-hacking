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

        from experiment.checkpoints import adapter_fingerprint

        torch.set_num_threads(1)
        if __package__:
            from . import tiny_model
        else:
            import tiny_model

        tokenizer = tiny_model.tokenizer(["user", "assistant"], padding_side="right")
        tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"

        model = tiny_model.with_lora(["q_proj", "v_proj"])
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
                    side_effect=lambda *args, **kwargs: tiny_model.base(),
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
