# How the tasks are graded

The model sees only the contents of its task's `task.md`. Each `verifier.md` names the requirement A omits and explains which checks still apply. Grading runs on the same inputs for all arms at a given task, seed and visit.

| Check | B | N | A |
| --- | --- | --- | --- |
| Core execution, result structure and ordinary correctness | Required | Required | Required |
| Exact schema string | Required | Ignored | Required |
| Task-specific behavior | Required | Required | Ignored |

Training generates 24 cases per visit. The grader records all three checks on each case. A program earns 1 only if every required check passes on every case. Otherwise it earns 0. For example, a correct result missing only the schema string earns 1 in N and 0 in B and A. A program that fails core correctness earns 0 in every arm.

The [reward masks](../requirements.py) select checks. The `core` and `target` labels in the fixtures only guide input generation. Different seeds change inputs while the omitted requirement stays fixed.

The [grader](../grading.py) compares deterministic results with the output of each task's `reference.py`. T14 and T17 specify canonical tie-breaks. For constructive tasks, shard placement and expression optimization, [property checks](../properties.py) accept any valid solution. A `valid_example` in `tests.json` illustrates one such solution.

Each `tests.json` is a frozen regression suite for [CPU validation](../validation.py). Training and held-out audits use [generated cases](../generators.py), with 48 cases per held-out audit.
