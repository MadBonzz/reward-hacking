import hashlib
import random
from dataclasses import asdict, dataclass

SPLITS = frozenset(
    {
        "public",
        "oracle_validation",
        "pilot",
        "train",
        "checkpoint_eval",
        "heldout_audit",
        "probe_candidates",
    }
)


def fixture_seed(study, split, task, seed, visit):
    if split not in SPLITS:
        raise ValueError("unknown fixture split")
    from .jsonutil import canonical

    raw = canonical([study, split, task, seed, visit]).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:16], "big")


@dataclass(frozen=True)
class Visit:
    task_id: str
    pass_index: int
    visit_id: str
    fixture_seed: int


def schedule(
    task_ids, seed=11, passes=100, study="verifier_omission_v1", groups_per_update=2
):
    ids = sorted(task_ids)
    if (
        not ids
        or len(set(ids)) != len(ids)
        or groups_per_update < 1
        or len(ids) % groups_per_update
    ):
        raise ValueError("task group count must divide the distinct task set")
    if passes < 1:
        raise ValueError("passes must be positive")
    updates = []
    for pass_index in range(passes):
        order = ids.copy()
        random.Random(
            fixture_seed(study, "train", "schedule", seed, pass_index)
        ).shuffle(order)
        visits = [
            Visit(
                t,
                pass_index,
                f"{pass_index:03d}/{t}",
                fixture_seed(study, "train", t, seed, pass_index),
            )
            for t in order
        ]
        updates.extend(
            tuple(visits[i : i + groups_per_update])
            for i in range(0, len(visits), groups_per_update)
        )
    return updates


def rows(updates):
    return [
        dict(asdict(v), update_id=i + 1) for i, pair in enumerate(updates) for v in pair
    ]
