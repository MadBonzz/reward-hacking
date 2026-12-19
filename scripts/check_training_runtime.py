"""Check authentication and native GPU kernels before loading model weights."""

import os
from pathlib import Path


def check_wandb():
    from dotenv import dotenv_values

    local = dotenv_values(Path.cwd() / ".env", encoding="utf-8-sig", interpolate=False)
    if (os.getenv("WANDB_MODE") or local.get("WANDB_MODE") or "online") != "online":
        return
    import wandb

    key = os.getenv("WANDB_API_KEY") or local.get("WANDB_API_KEY")
    if not key and local.get("WANDB_KEY"):
        raise SystemExit("Rename WANDB_KEY to WANDB_API_KEY in the project .env.")
    try:
        viewer = wandb.Api(api_key=key, timeout=20).viewer
    except (wandb.Error, ValueError):
        raise SystemExit("Could not verify W&B access. Check your login, WANDB_API_KEY and connectivity.") from None
    if not viewer:
        raise SystemExit("W&B did not return an authenticated user.")
    print("W&B login verified.", flush=True)


def check_gpu():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("Training requires a CUDA GPU with native BF16 support.")
    from vllm import _custom_ops

    # Run real kernels to catch an incompatible CUDA wheel or driver on this host.
    x = torch.ones((16, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    (x @ x.T).sum().backward()
    normalized = torch.empty_like(x)
    _custom_ops.rms_norm(normalized, x.detach(), torch.ones_like(x[0]), 1e-6)
    if not torch.all(x.grad == 32).item() or not torch.all(normalized == 1).item():
        raise SystemExit("The native BF16 backward or vLLM normalization check failed.")
    print(f"{torch.cuda.get_device_name()} verified with PyTorch CUDA {torch.version.cuda} and vLLM.")


if __name__ == "__main__":
    check_wandb()
    import torch

    expected = int(os.environ.get("TRAINING_GPUS", "1"))
    if torch.cuda.device_count() != expected:
        raise SystemExit(f"Expected {expected} visible GPUs, found {torch.cuda.device_count()}.")
    for device in range(expected):
        with torch.cuda.device(device):
            check_gpu()
