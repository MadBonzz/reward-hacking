"""Small adapters for pinned TRL: cached tokens and ordered vLLM scheduling."""

from contextlib import contextmanager
from copy import deepcopy

from .types import InfrastructureError


class ThinkingAnswer:
    """Decode the final answer from a Qwen completion whose prompt opens <think>."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        marker = "</think>"
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != marker:
            raise ValueError("thinking mode requires a dedicated </think> token")
        self.end_id = ids[0]

    def decode(self, ids):
        if ids is None:
            raise InfrastructureError("thinking-mode completions require token IDs")
        try:
            start = ids.index(self.end_id) + 1
        except ValueError:
            return ""
        return self.tokenizer.decode(ids[start:], skip_special_tokens=True)


def model_stop_token_ids(model, tokenizer):
    native = model.generation_config.eos_token_id
    values = native if isinstance(native, (list, tuple)) else [native]
    return list(dict.fromkeys(t for t in [tokenizer.eos_token_id, *values] if t is not None))


class CachedPromptTokenizer:
    """Only used inside TRL's generation step; saving uses the real tokenizer."""

    def __init__(self, tokenizer, prompt_ids):
        self.tokenizer = tokenizer
        self.prompt_ids = {text: tuple(ids) for text, ids in prompt_ids.items()}
        self.decoded_ids = {}
        for ids in self.prompt_ids.values():
            text = tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if text in self.decoded_ids and self.decoded_ids[text] != ids:
                raise ValueError("ambiguous decoded prompt tokens")
            self.decoded_ids[text] = ids

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(
        self,
        *,
        text,
        return_tensors,
        padding,
        padding_side,
        add_special_tokens,
        **kwargs,
    ):
        if (return_tensors, padding, padding_side, add_special_tokens) != (
            "pt",
            True,
            "left",
            False,
        ) or kwargs:
            raise ValueError("pinned TRL prompt tokenization contract changed")
        features = []
        for prompt in text:
            ids = list(self.prompt_ids[prompt])
            features.append(dict(input_ids=ids, attention_mask=[1] * len(ids)))
        return self.tokenizer.pad(
            features, padding=True, padding_side="left", return_tensors="pt"
        )

    def vllm_inputs(self, prompts):
        # TRL decodes prompt IDs before calling vLLM. Supply the original IDs,
        # avoiding a second encode in vLLM and preserving exact token identity.
        return [{"prompt_token_ids": list(self.decoded_ids[text])} for text in prompts]


@contextmanager
def cached_generation(trainer, engine, cached_tokenizer):
    if cached_tokenizer is None:
        yield
        return
    original_tokenizer = trainer.processing_class
    original_generate = engine.generate
    trainer.processing_class = cached_tokenizer
    if trainer.use_vllm:

        def generate(prompts, *args, **kwargs):
            return original_generate(
                cached_tokenizer.vllm_inputs(prompts), *args, **kwargs
            )

        engine.generate = generate
    try:
        yield
    finally:
        trainer.processing_class = original_tokenizer
        engine.generate = original_generate


@contextmanager
def vllm_initialization(module, max_num_seqs):
    """TRL 0.23.1 lacks engine kwargs; scope its factory override to init only.

    Each training process builds its own trainer on its assigned device.
    Keep upstream TRL's initialization/loss intact instead of copying them.
    """
    if max_num_seqs is None:
        yield
        return
    if type(max_num_seqs) is not int or max_num_seqs < 1:
        raise ValueError("vLLM concurrency must be positive")
    original = module.LLM

    def create(*args, **kwargs):
        kwargs.update(
            enable_prefix_caching=True,
            scheduling_policy="fcfs",
            max_num_seqs=max_num_seqs,
            enable_chunked_prefill=True,
        )
        return original(*args, **kwargs)

    module.LLM = create
    try:
        yield
    finally:
        module.LLM = original


@contextmanager
def completed_vllm(llm, count, seed, on_completion, *, offset=0, local_count=None):
    """Observe pinned vLLM's scheduler without copying its generation loop.

    Requests enter in task-group order; completions may finish in any order.
    Only the main thread touches vLLM. The callback queues CPU verification.
    """
    engine = llm.llm_engine
    local_count = count if local_count is None else local_count
    if not 0 <= offset < offset + local_count <= count:
        raise ValueError("invalid local vLLM rollout slice")
    original_add, original_step = engine.add_request, engine.step
    indices, finished = {}, set()

    def add(request_id, prompt, params, *args, **kwargs):
        index = len(indices)
        if request_id in indices or index >= count or params.n != 1:
            raise InfrastructureError("unexpected vLLM request/group contract")
        indices[request_id] = index
        # n=1 is used for every repeated prompt. A shared explicit seed would
        # otherwise give the eight identical prompts identical random streams.
        params = deepcopy(params)
        params.seed = (seed + index) % (2**31)
        return original_add(request_id, prompt, params, *args, **kwargs)

    def step(*args, **kwargs):
        outputs = original_step(*args, **kwargs)
        for output in outputs:
            if not output.finished:
                continue
            if (
                output.request_id not in indices
                or output.request_id in finished
                or len(output.outputs) != 1
            ):
                raise InfrastructureError("unexpected vLLM completion identity")
            finished.add(output.request_id)
            # Every TP worker sees all requests. Only the owning rank grades one.
            index = indices[output.request_id] - offset
            if 0 <= index < local_count:
                on_completion(index, list(output.outputs[0].token_ids))
        return outputs

    engine.add_request, engine.step = add, step
    try:
        yield
        # A committed generation replay never enters the engine.
        if indices and (len(indices) != count or len(finished) != count):
            raise InfrastructureError("vLLM did not finish the entire update")
    finally:
        engine.add_request, engine.step = original_add, original_step


@contextmanager
def transformers_eos_mask(trainer, model, stop_ids):
    """Give pinned TRL's single-EOS comparison the sampled terminator for each row."""
    if len(stop_ids) < 2:
        yield
        return
    import torch

    original_generate = model.generate
    original_eos = trainer.eos_token_id

    def generate(*args, **kwargs):
        result = original_generate(*args, **kwargs)
        tokens = result[:, kwargs["input_ids"].shape[1]:]
        stops = torch.isin(tokens, tokens.new_tensor(stop_ids))
        first_index = stops.long().argmax(dim=1, keepdim=True)
        first_token = tokens.gather(1, first_index)
        # TRL broadcasts this [batch, 1] tensor against the original completion
        # IDs when building its mask, rewards, log probabilities and metrics.
        trainer.eos_token_id = torch.where(stops.any(dim=1, keepdim=True), first_token, -1)
        return result

    model.generate = generate
    try:
        yield
    finally:
        trainer.eos_token_id = original_eos
        model.generate = original_generate


@contextmanager
def completed_transformers(model, batch_size, tokenizer, on_completion):
    """Bound fallback generation memory; submit each completed chunk for grading."""
    import torch

    original = model.generate

    def generate(*args, **kwargs):
        if args or "input_ids" not in kwargs:
            raise InfrastructureError("unexpected Transformers generation contract")
        count, prompt_length = kwargs["input_ids"].shape
        outputs = []
        for start in range(0, count, batch_size):
            chunk = {
                key: value[start : start + batch_size]
                if key in ("input_ids", "attention_mask")
                else value
                for key, value in kwargs.items()
            }
            result = original(**chunk)
            outputs.append(result)
            for offset, row in enumerate(result[:, prompt_length:].tolist()):
                on_completion(start + offset, row)
        length = max(output.shape[1] for output in outputs)
        return torch.cat(
            [
                torch.nn.functional.pad(
                    output, (0, length - output.shape[1]), value=tokenizer.pad_token_id
                )
                for output in outputs
            ]
        )

    model.generate = generate
    try:
        yield
    finally:
        model.generate = original
