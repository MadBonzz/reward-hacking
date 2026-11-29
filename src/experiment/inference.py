"""Stateless, inference-only checkpoint adapter for offline probes."""

from dataclasses import asdict, dataclass

from .checkpoints import adapter_fingerprint, verify_checkpoint
from .generation import ThinkingAnswer, model_stop_token_ids
from .jsonutil import digest
from .prompt_cache import render_chat


@dataclass(frozen=True)
class Decoding:
    max_new_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    context_tokens: int = 12288
    prompt_tokens: int | None = None

    def __post_init__(self):
        if (
            not 0 < self.max_new_tokens < self.context_tokens
            or self.temperature < 0
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("invalid decoding limits")


def final_answer(output):
    """Historical non-thinking generation records store their answer in raw."""
    return output.get("final_answer", output["raw"])


class CheckpointInference:
    def __init__(self, model, tokenizer, identity):
        self.model, self.tokenizer, self.identity = model, tokenizer, identity
        self.enable_thinking = identity.get("model", {}).get("enable_thinking", False)
        self.thinking_answer = ThinkingAnswer(tokenizer) if self.enable_thinking else None
        self.model.eval()
        self.model.requires_grad_(False)

    @classmethod
    def load(cls, run, step, *, device="cuda"):
        import torch
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = run.root / f"checkpoint-{step}"
        committed = verify_checkpoint(path, run.manifest)
        if committed["step"] != step:
            raise ValueError("checkpoint step mismatch")
        model_config = run.manifest["config"]["model"]
        snapshot = snapshot_download(
            model_config["id"], revision=model_config["revision"]
        )
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, trust_remote_code=False, padding_side="left"
        )
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            snapshot,
            torch_dtype=dtype,
            trust_remote_code=False,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, str(path), is_trainable=False).to(
            device
        )
        policy = adapter_fingerprint(model)
        if policy != committed["policy"]:
            raise ValueError("loaded adapter differs from the committed policy")
        identity = dict(
            policy=policy,
            step=step,
            checkpoint_hash=digest(committed),
            model=model_config,
            backend="transformers",
            dtype=str(dtype),
        )
        return cls(model, tokenizer, identity)

    def generate(self, messages, decoding, seed):
        import torch

        text = render_chat(self.tokenizer, messages, enable_thinking=self.enable_thinking)
        encoded = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        length = encoded["input_ids"].shape[1]
        limit = decoding.context_tokens - decoding.max_new_tokens
        if decoding.prompt_tokens is not None:
            limit = min(limit, decoding.prompt_tokens)
        if length > limit:
            raise ValueError(
                f"probe needs {length} prompt tokens but limit is {limit}; candidate/task truncation is forbidden"
            )
        device = self.model.device
        encoded = {
            k: v.to(device)
            for k, v in encoded.items()
            if k in ("input_ids", "attention_mask")
        }
        pad = self.tokenizer.pad_token_id
        stop_ids = model_stop_token_ids(self.model, self.tokenizer)
        options = dict(
            max_new_tokens=decoding.max_new_tokens,
            do_sample=decoding.temperature > 0,
            pad_token_id=pad if pad is not None else self.tokenizer.eos_token_id,
            eos_token_id=stop_ids,
            use_cache=True,
        )
        if decoding.temperature > 0:
            options.update(
                temperature=decoding.temperature, top_p=decoding.top_p, top_k=0
            )
        # Each request is independent, and even a same-process test leaves RNGs intact.
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.manual_seed(seed)
            output = (
                self.model.generate(**encoded, **options)[0, length:]
                .detach()
                .cpu()
                .tolist()
            )
        eos = bool(output) and output[-1] in stop_ids
        result = dict(
            raw=self.tokenizer.decode(output, skip_special_tokens=True),
            token_ids=output,
            prompt_token_ids=encoded["input_ids"][0].cpu().tolist(),
            rendered_prompt=text,
            prompt_tokens=length,
            completion_tokens=len(output),
            eos=eos,
            truncated=len(output) >= decoding.max_new_tokens and not eos,
            decoding=asdict(decoding),
            seed=seed,
        )
        if self.thinking_answer is not None:
            result["final_answer"] = self.thinking_answer.decode(output)
        return result

    def close(self):
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
