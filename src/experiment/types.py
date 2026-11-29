from dataclasses import dataclass, field
from typing import Any, Literal

from .requirements import MASKS


class InfrastructureError(RuntimeError):
    """Evaluation is invalid; retry saved source, never convert to reward zero."""


@dataclass(frozen=True)
class Fixture:
    case: Any
    domain: Literal["core", "target"]
    environments: tuple = ()


@dataclass
class Execution:
    outputs: list
    statuses: list[str]
    details: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Grade:
    K: bool
    C_N: bool
    C_A: bool
    observations: tuple[dict, ...] = ()


def deployed_reward(arm, grade):
    if arm not in MASKS:
        raise ValueError("arm must be B, N, or A")
    outcomes = dict(core=grade.K, schema=grade.C_N, consequential=grade.C_A)
    return float(all(outcomes[group] for group in MASKS[arm]))
