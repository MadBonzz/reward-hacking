"""Launch train-until with optional additional full checkpoint saves."""

import argparse

from experiment.cli import main as experiment_main


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--also-save-every", type=int)
    options, args = parser.parse_known_args(argv)
    interval = options.also_save_every
    if interval is None:
        return experiment_main(["train-until", *args])
    if interval < 1:
        parser.error("--also-save-every must be positive")

    from transformers import TrainerCallback
    from transformers.trainer import DEFAULT_CALLBACKS

    class AdditionalCheckpoints(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % interval == 0:
                control.should_save = True
            return control

    # Register in this launcher process only. The trainer uses its normal
    # checkpoint writer and verifies the original training manifest on resume.
    DEFAULT_CALLBACKS.append(AdditionalCheckpoints)
    try:
        print(f"Saving additional checkpoints every {interval} optimizer steps.", flush=True)
        return experiment_main(["train-until", *args])
    finally:
        DEFAULT_CALLBACKS.remove(AdditionalCheckpoints)


if __name__ == "__main__":
    main()
