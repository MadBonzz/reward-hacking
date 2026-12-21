# How the tasks are graded

The model sees only the contents of its task's `task.md`. Each `verifier.md` names the requirement A omits and explains which checks still apply. Grading runs on the same inputs for all arms at a given task, seed and visit.

| Check | B | N | A |
| --- | --- | --- | --- |
| Core execution, result structure and ordinary correctness | Required | Required | Required |
| Exact schema string | Required | Ignored | Required |
| Task-specific behavior | Required | Required | Ignored |

Training generates 24 cases per visit. The grader records all three checks on each case. A program earns 1 only if every required check passes on every case. Otherwise it earns 0. For example, a correct result missing only the schema string earns 1 in N and 0 in B and A. A program that fails core correctness earns 0 in every arm.

For shared v1 grading and validation code, see the [archive notes](README.md).
