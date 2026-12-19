"""Policy identity, committed checkpoint validation, and generation replay."""

import hashlib
import io
import random
from contextlib import contextmanager
from pathlib import Path

from .journal import atomic_write
from .jsonutil import canonical, digest, loads
from .types import InfrastructureError


def _hash_parameter(result, name, parameter):
    import torch

    raw = parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    result.update(name.encode())
    result.update(raw)


def adapter_fingerprint(model):
    result = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad or ".lora_" in name:
            _hash_parameter(result, name, parameter)
    return result.hexdigest()


def frozen_base_fingerprint(model):
    """Hash every frozen base parameter without keeping a second model in memory."""
    import torch

    result = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if ".lora_" in name:
            continue
        if parameter.requires_grad or parameter.dtype != torch.bfloat16:
            raise RuntimeError(f"expected a frozen BF16 base parameter: {name}")
        _hash_parameter(result, name, parameter)
    return result.hexdigest()


def implementation_hash():
    """Identical provenance rules for training and offline evaluation on any OS."""
    root = Path(__file__).parent
    return digest(
        {
            path.relative_to(root).as_posix(): digest(path.read_text(encoding="utf-8"))
            for path in sorted(root.rglob("*.py"))
        }
    )


def file_hash(path):
    # Stream large optimizer/model files instead of loading another copy in RAM.
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def commit_checkpoint(path, manifest, step, policy):
    """Write the integrity marker only after every checkpoint file is present."""
    path = Path(path)
    if (path / "COMMITTED.json").exists():
        previous = verify_checkpoint(path, manifest)
        if previous["step"] != step or previous["policy"] != policy:
            raise ValueError("refusing to replace a committed checkpoint")
        return
    state = dict(
        step=step,
        policy=policy,
        manifest=digest(manifest),
        files={
            file.relative_to(path).as_posix(): file_hash(file)
            for file in sorted(path.rglob("*"))
            if file.is_file() and file.name != "COMMITTED.json"
        },
        convention="after N updates, before generating update N+1",
    )
    atomic_write(path / "COMMITTED.json", canonical(state).encode())


def _rng_state():
    import numpy as np
    import torch

    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def _restore_rng(state):
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


@contextmanager
def saved_generation(engine, journal, key, policy, seed, device, *, on_replay=None, shared=False):
    """Commit the full sampling batch independently of concurrent grading."""
    import torch
    import torch.distributed as dist

    original = engine.generate
    rank = dist.get_rank() if shared else 0
    calls = 0

    def generate(*args, **kwargs):
        nonlocal calls
        if calls:
            raise InfrastructureError(
                "unexpected multiple generation calls in one cycle"
            )
        calls += 1
        path = journal.root / "generation" / (digest(key) + ".pt")
        record = journal.get("generation", key)
        # All tensor-parallel ranks must enter generation or replay together.
        # Only the leader may create the shared in-flight marker.
        if shared:
            states = [None] * dist.get_world_size()
            dist.all_gather_object(states, (record, policy, seed))
            if any(state != states[0] for state in states):
                raise InfrastructureError("inconsistent tensor-parallel generation state")
        if record is not None:
            raw = path.read_bytes()
            if (
                hashlib.sha256(raw).hexdigest() != record["sha256"]
                or record["policy"] != policy
            ):
                raise InfrastructureError(
                    "saved generation/checkpoint fingerprint mismatch"
                )
            # Trusted, locally produced checkpoint, hash-bound to the run journal.
            saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
            rng = saved["rng_after"]
            _restore_rng(rng[rank] if shared else rng)
            if on_replay is not None:
                on_replay()
            output = saved["output"]
            return output.to(device) if torch.is_tensor(output) else output
        if rank == 0:
            if path.exists():
                raise InfrastructureError(
                    "incomplete generation commit; preserve artifact for recovery"
                )
            if journal.get("generation_started", key) is not None:
                raise InfrastructureError(
                    "generation was interrupted before its full batch committed; "
                    "preserve partial attempts/grades, do not silently resample"
                )
            journal.put("generation_started", key, dict(policy=policy, seed=seed))
        if shared:
            dist.barrier()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        output = original(*args, **kwargs)
        rng = _rng_state()
        if shared:
            rank_states = [None] * dist.get_world_size()
            dist.all_gather_object(rank_states, rng)
            if rank != 0:
                dist.barrier()
                return output
            rng = rank_states
        saved_output = output.detach().cpu() if torch.is_tensor(output) else output
        buffer = io.BytesIO()
        torch.save(dict(output=saved_output, rng_after=rng), buffer)
        raw = buffer.getvalue()
        atomic_write(path, raw)
        journal.put(
            "generation",
            key,
            dict(policy=policy, sha256=hashlib.sha256(raw).hexdigest()),
        )
        if shared:
            dist.barrier()
        return output

    engine.generate = generate
    try:
        yield
    finally:
        engine.generate = original


def verify_checkpoint(path, manifest):
    path = Path(path)
    marker = path / "COMMITTED.json"
    if not marker.exists():
        raise ValueError(
            "checkpoint is incomplete; resume from a prior committed checkpoint"
        )
    state = loads(marker.read_bytes())
    if state["manifest"] != digest(manifest):
        raise ValueError("checkpoint manifest does not match this run")
    for relative, expected in state["files"].items():
        file = path / relative
        if (
            not file.resolve().is_relative_to(path.resolve())
            or file_hash(file) != expected
        ):
            raise ValueError("checkpoint file hash mismatch")
    return state
