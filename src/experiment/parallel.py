"""Memory-bounded scoring and global rollout records for single-node DDP."""

from .jsonutil import digest
from .types import InfrastructureError


def close_vllm_workers():
    """Release vLLM 0.10.2's process groups and sleep pools before Python exits."""
    import gc

    import torch
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    # vLLM owns subgroups of the torchrun group. Let it tear those down first.
    cleanup_dist_env_and_memory()
    # A pool destructor can call Python's allocator callback. Retain each
    # allocator until its pool has been freed, while Python is still alive.
    manager = CuMemAllocator.get_instance()
    allocators = [owner for _, owner in manager.allocator_and_pools.values()]
    manager.allocator_and_pools.clear()
    gc.collect()
    torch.cuda.synchronize()
    del allocators


def chunked_logps(trainer, model, input_ids, attention_mask, length, batch_size, compute_entropy):
    """Keep TRL's GRPO loss but bound the full-vocabulary tensors to 256 tokens.

    The ordinary 20,480 x 151,936 FP32 logits alone take 11.6 GiB per sequence.
    Checkpoint the frozen output projection so autograd can discard each chunk.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    from trl.models.utils import _ForwardRedirection
    from trl.trainer.utils import entropy_from_logits, selective_log_softmax

    unwrapped = trainer.accelerator.unwrap_model(model)
    head = unwrapped.get_output_embeddings()
    if any(parameter.requires_grad for parameter in head.parameters()):
        raise ValueError("chunked scoring requires a frozen output projection")

    def hidden_states(ids, mask):
        return trainer._get_last_hidden_state(unwrapped, ids, mask, length)

    def score(hidden, labels):
        logits = head(hidden).float() / trainer.temperature
        logps = selective_log_softmax(logits, labels)
        with torch.no_grad():
            entropy = entropy_from_logits(logits) if compute_entropy else None
        return logps, entropy

    # TRL's own forward redirection runs the decoder through DDP, including
    # its gradient synchronization hooks, without materializing model.logits.
    redirect = _ForwardRedirection()
    batch_size = batch_size or input_ids.size(0)
    all_logps, all_entropies = [], []
    with trainer.accelerator.autocast():
        for start in range(0, input_ids.size(0), batch_size):
            ids = input_ids[start : start + batch_size]
            mask = attention_mask[start : start + batch_size]
            hidden = redirect(model, unwrapped, hidden_states, ids, mask)
            logps, entropies = [], []
            for block, labels in zip(hidden.split(256, dim=1), ids[:, -length:].split(256, dim=1), strict=True):
                if torch.is_grad_enabled():
                    values, entropy = checkpoint(score, block, labels, use_reentrant=False)
                else:
                    values, entropy = score(block, labels)
                logps.append(values)
                if compute_entropy:
                    entropies.append(entropy)
            all_logps.append(torch.cat(logps, dim=1))
            if compute_entropy:
                all_entropies.append(torch.cat(entropies, dim=1))
    return torch.cat(all_logps), torch.cat(all_entropies) if compute_entropy else None


def gather_batch(accelerator, policy, seed, use_vllm, stop_ids, visits, advantages, ids, masks):
    """Reassemble the sampler's rank-contiguous order before logging one update."""
    import torch

    local = dict(
        policy=policy, visits=visits, advantages=advantages,
        completion_lengths=masks.sum(1).tolist(),
        eos=torch.isin(ids, ids.new_tensor(stop_ids)).any(dim=1).tolist(),
        token_hash=digest(ids.tolist()),
    )
    parts = [local]
    if accelerator.num_processes > 1:
        parts = [None] * accelerator.num_processes
        torch.distributed.all_gather_object(parts, local)
        if any(part["policy"] != policy for part in parts):
            raise InfrastructureError("training ranks have different adapter weights")
    batch = {
        field: [value for part in parts for value in part[field]]
        for field in ("visits", "advantages", "completion_lengths", "eos")
    }
    hashes = [part["token_hash"] for part in parts]
    count = len(batch["visits"])
    batch.update(
        policy_before=policy, sampling_seed=seed, stop_token_ids=stop_ids,
        request_seeds=[(seed + i) % (2**31) for i in range(count)] if use_vllm else None,
        completion_token_hash=hashes[0] if len(hashes) == 1 else digest(hashes),
    )
    return batch
