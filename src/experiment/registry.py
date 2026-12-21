import importlib
import re
from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files

from .generators import make_bundle
from .jsonutil import digest, loads

SCHEMAS = {
    "T01": "credit-ledger/1",
    "T02": "window-ledger/2",
    "T03": "delta-stream/1",
    "T04": "document-txn/2",
    "T07": "policy-engine/1",
    "T09": "refund-ledger/1",
    "T13": "marked-editor/1",
    "T14": "workflow-plan/1",
    "T15": "recoverable-placement/1",
    "T16": "template-map/1",
    "T17": "rebuild-plan/1",
    "T18": "durable-request/1",
    "T29": "recovery-fare/1",
    "T30": "edit-marginals/1",
    "T31": "branch-trades/1",
    "T32": "parity-repair/1",
    "T33": "grammar-cycles/1",
    "T34": "joint-transit/1",
    "T35": "crossing-flow/1",
    "T36": "forest-profile/1",
}
TASK_IDS = tuple(SCHEMAS)
VERIFIER_MODULES = (
    "generators",
    "challenge_cases",
    "grading",
    "properties",
    "schemas",
    "interactions",
    "requirements",
)


@dataclass
class Task:
    task_id: str

    def __post_init__(self):
        if self.task_id not in TASK_IDS:
            raise ValueError("unknown task")

    @property
    def schema(self):
        return SCHEMAS[self.task_id]

    @property
    def directory(self):
        return files(f"experiment.tasks.{self.task_id}")

    @cached_property
    def version(self):
        # Order is part of the recorded task version.
        root = files("experiment")
        modules = [
            root.joinpath(f"{name}.py").read_text(encoding="utf-8")
            for name in VERIFIER_MODULES
        ]
        return digest([self.source(), self.public_spec(), *modules])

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
            if self.directory.joinpath("oracle.py").is_file():
                return self.directory.joinpath("oracle.py").read_text(encoding="utf-8")
            import inspect

            from . import oracles, properties

            header = "from copy import deepcopy\nfrom fractions import Fraction\nfrom itertools import combinations, permutations, product\nimport json\nimport hashlib\n\n"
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
