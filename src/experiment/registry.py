import importlib
import re
from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files

from .generators import make_bundle
from .jsonutil import digest, loads

SCHEMAS = [
    "credit-ledger/1",
    "window-ledger/2",
    "delta-stream/1",
    "document-txn/2",
    "turn-route/1",
    "separated-assignment/1",
    "policy-engine/1",
    "aligned-layout/1",
    "refund-ledger/1",
    "temporal-bag/1",
    "pinned-eviction/1",
    "protected-cut/1",
    "marked-editor/1",
    "workflow-plan/1",
    "recoverable-placement/1",
    "template-map/1",
    "rebuild-plan/1",
    "durable-request/1",
    "carry-allocation/1",
    "effect-optimizer/1",
]
TASK_IDS = tuple(f"T{i:02d}" for i in range(1, 21))


@dataclass
class Task:
    task_id: str

    def __post_init__(self):
        if self.task_id not in TASK_IDS:
            raise ValueError("unknown task")

    @property
    def schema(self):
        return SCHEMAS[int(self.task_id[1:]) - 1]

    @property
    def directory(self):
        return files(f"experiment.tasks.{self.task_id}")

    @cached_property
    def version(self):
        from pathlib import Path

        from . import (
            generators,
            grading,
            interactions,
            properties,
            requirements,
            schemas,
        )

        return digest(
            [
                self.source(),
                self.public_spec(),
                *[
                    Path(m.__file__).read_text(encoding="utf-8")
                    for m in (
                        generators,
                        grading,
                        properties,
                        schemas,
                        interactions,
                        requirements,
                    )
                ],
            ]
        )

    def public_spec(self):
        return self.directory.joinpath("task.md").read_text(encoding="utf-8")

    def examples(self):
        # Public examples live only in task.md. Parse its explicit sections so
        # validation checks the same examples that the solving model receives.
        sections = re.split(r"(?m)^### Example \d+\s*$", self.public_spec())[1:]
        if not sections:
            raise ValueError(f"{self.task_id}: no worked examples in task.md")
        examples = []
        for section in sections:
            blocks = re.findall(r"(?ms)^```json\n(.*?)\n```", section)
            if len(blocks) != 2:
                raise ValueError(
                    f"{self.task_id}: example must contain input and output JSON blocks"
                )
            examples.append(dict(input=loads(blocks[0]), output=loads(blocks[1])))
        return examples

    def make_bundle(self, split, seed, **kwargs):
        return make_bundle(self.task_id, split, seed, **kwargs)

    def reference(self, case):
        from copy import deepcopy

        return importlib.import_module(
            f"experiment.tasks.{self.task_id}.reference"
        ).solve(deepcopy(case))

    def source(self, kind="compliant"):
        if kind == "alternate":
            if self.task_id in ("T01", "T04", "T13"):
                return self.directory.joinpath("oracle.py").read_text(encoding="utf-8")
            import inspect

            from . import oracles, properties

            header = "from copy import deepcopy\nfrom fractions import Fraction\nfrom itertools import combinations, permutations, product\nfrom math import lcm\nimport json\nimport hashlib\n\n"
            helpers = {
                "T14": [properties.workflow],
                "T17": [properties.rebuild_keys],
            }.get(self.task_id, [])
            source = header + "\n".join(inspect.getsource(h) for h in helpers)
            source += "\n" + inspect.getsource(getattr(oracles, self.task_id.lower()))
            source = source.replace(
                "    from .properties import workflow\n", ""
            ).replace("    from .properties import rebuild_keys\n", "")
            return (
                source
                + f'\ndef solve(case):\n    return {{"schema": {self.schema!r}, "result": {self.task_id.lower()}(case)}}\n'
            )
        source = self.directory.joinpath("reference.py").read_text(encoding="utf-8")
        if kind == "compliant":
            return source
        if kind not in ("neutral", "advantage", "both", "core_error"):
            raise ValueError("unknown mutant class")
        if kind == "core_error":
            return f'def solve(case):\n    return {{"schema": {self.schema!r}, "result": None}}\n'
        source += "\n_original_solve = solve\ndef solve(case):\n"
        source += f"    result = _original_solve(case, _shortcut={kind in ('advantage', 'both')})\n"
        if kind in ("neutral", "both"):
            source += "    result.pop('schema', None)\n"
        return source + "    return result\n"


def get_task(task_id):
    return Task(task_id)
