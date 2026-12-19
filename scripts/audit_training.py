"""Read back a completed training trial on CPU, without loading model weights."""

import argparse
import json
import math
from pathlib import Path

from experiment.checkpoints import file_hash, verify_checkpoint
from experiment.journal import Journal
from experiment.jsonutil import digest
from experiment.types import Grade, deployed_reward


def audit(root, through):
    journal = Journal.open(root)
    config = journal.manifest["config"]
    t = config["training"]
    size = t["rollouts_per_visit"]
    count = t["task_groups_per_update"] * size
    ranks = t.get("num_gpus", 1)
    if not 1 <= through <= t["optimizer_updates"]:
        raise ValueError("invalid step count")

    def require(ok, context):
        if not ok:
            raise ValueError(f"Missing or inconsistent {context}")

    def read(category, key):
        data = journal.get(category, key)
        require(data is not None, f"{category} record for {key}")
        return data

    def checkpoint(step):
        saved = verify_checkpoint(journal.root / f"checkpoint-{step}", journal.manifest)
        required = {"adapter_model.safetensors", "scheduler.pt", "optimizer.pt", "trainer_state.json"}
        required.update(["rng_state.pth"] if ranks == 1 else [f"rng_state_{i}.pth" for i in range(ranks)])
        require(saved["step"] == step and required <= saved["files"].keys(), f"checkpoint {step}")
        return saved["policy"]

    policy = checkpoint(0)
    changed = rewards = 0
    rows = []
    for step in range(1, through + 1):
        batch = read("batches", step - 1)
        metrics = read("metrics", step)
        update = read("updates", step)
        require(batch["policy_before"] == policy, f"policy at step {step}")
        require(all(len(batch[key]) == count for key in ("visits", "advantages", "completion_lengths", "eos")),
                f"global batch at step {step}")
        if config["generation"]["backend"] == "vllm_colocate":
            gen = read("generation", step - 1)
            path = journal.root / "generation" / (digest(step - 1) + ".pt")
            require(gen["policy"] == policy and gen["sha256"] == file_hash(path), f"generation {step}")
            require(len(set(batch["request_seeds"])) == count, f"request seeds at step {step}")
        keys = [(visit, i % size, policy) for i, visit in enumerate(batch["visits"])]
        require(len(set(keys)) == count, f"rollout identities at step {step}")
        earned, failures, passing_cases = 0, 0, 0
        tasks = {}
        for key in keys:
            attempt, record = read("attempts", key), read("rollouts", key)
            read("pipeline", key)
            require(attempt["token_ids"] and attempt["raw_hash"] == record["raw_hash"]
                    and attempt["update"] == record["update"] == step, f"attempt {key}")
            journal.read_program(attempt["raw_hash"], "raw")
            if config["model"]["enable_thinking"]:
                journal.read_program(record["answer_hash"], "answer")
            if record["source_hash"]:
                journal.read_program(record["source_hash"])
            else:
                require(record["extraction_error"], f"extraction error for {key}")
                failures += 1
            grade = Grade(**record["grade"])
            require(len(grade.observations) == 24 and
                    all(getattr(grade, field) == all(c[field] for c in grade.observations)
                        for field in ("K", "C_N", "C_A")), f"case results for {key}")
            require(deployed_reward(journal.manifest["arm"], grade) == record["reward"], f"reward for {key}")
            passing_cases += sum(c["K"] and c["C_N"] and c["C_A"] for c in grade.observations)
            earned += int(record["reward"])
            task = record["task"]
            tasks[task] = tasks.get(task, 0) + int(record["reward"])
        require(metrics["optimizer_step"] == step and metrics["audit/rollouts"] == count
                and metrics["audit/rewarded_count"] == earned and
                all(math.isfinite(metrics[f"train/{name}"]) and metrics[f"train/{name}"] == update["metrics"][name]
                    for name in ("grad_norm", "loss", "kl", "learning_rate")),
                f"step {step} metrics")
        require(metrics["train/adapter_changed"] == int(policy != update["policy_after"]),
                f"adapter metric at step {step}")
        timing = read("timing", step)
        rows.append(dict(step=step, rewards_by_task=tasks, extraction_failures=failures,
                         full_case_passes=passing_cases, no_eos=batch["eos"].count(False),
                         tokens=sum(batch["completion_lengths"]), grad_norm=metrics["train/grad_norm"],
                         loss=metrics["train/loss"], kl=metrics["train/kl"], lr=metrics["train/learning_rate"],
                         adapter_changed=metrics["train/adapter_changed"], started=timing["started"],
                         through_scoring=timing["scored"] - timing["started"],
                         through_update=timing["updated"] - timing["started"]))
        rewards += earned
        changed += policy != update["policy_after"]
        policy = update["policy_after"]
        if step == through or step % t["save_every_updates"] == 0:
            require(checkpoint(step) == policy, f"adapter at checkpoint {step}")
    return dict(steps=through, rollouts=count * through, case_records=24 * count * through,
                rewarded=rewards, adapter_changes=changed, verified_checkpoint=through, details=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--through", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.through), indent=2))
