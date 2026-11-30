import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the training packages")
class CheckpointCadenceTests(unittest.TestCase):
    def test_old_fifty_step_run_resumes_on_absolute_five_step_boundaries(self):
        from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainerCallback, TrainingArguments

        from scripts import train_until

        class StopAtTwo(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == 2:
                    control.should_save = control.should_training_stop = True
                return control

        with tempfile.TemporaryDirectory() as directory:
            args = TrainingArguments(
                output_dir=directory, use_cpu=True, max_steps=11, save_steps=50,
                per_device_train_batch_size=1, gradient_accumulation_steps=2,
                report_to=[], disable_tqdm=True, dataloader_pin_memory=False,
            )
            model = GPT2Config(vocab_size=8, n_embd=8, n_layer=1, n_head=1, n_positions=4)
            data = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}] * 4
            root = Path(directory)

            def trainer(**kwargs):
                return Trainer(model=GPT2LMHeadModel(model), args=args, train_dataset=data, **kwargs)

            trainer(callbacks=[StopAtTwo()]).train()
            checkpoint = root / "checkpoint-2"
            restored_state = (checkpoint / "trainer_state.json").read_bytes()

            def resume(argv):
                self.assertEqual(argv, ["train-until", "--resume", str(checkpoint)])
                trainer().train(resume_from_checkpoint=str(checkpoint))

            with patch.object(train_until, "experiment_main", side_effect=resume):
                train_until.main(["--also-save-every", "5", "--resume", str(checkpoint)])
            self.assertEqual((checkpoint / "trainer_state.json").read_bytes(), restored_state)
            self.assertEqual({p.name for p in root.glob("checkpoint-*")},
                             {"checkpoint-2", "checkpoint-5", "checkpoint-10", "checkpoint-11"})
            for step in (5, 10):
                files = {p.name for p in (root / f"checkpoint-{step}").iterdir()}
                self.assertTrue({"optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"} <= files)
