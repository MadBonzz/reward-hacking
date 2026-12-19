"""Offline checkpoint panels. No optimizer, training callback, or context reuse."""

from dataclasses import asdict, dataclass

from .evaluation import evaluate_submission
from .inference import Decoding, final_answer
from .jsonutil import digest
from .probes import parse_response, probe_messages, public_rules
from .registry import get_task
from .schedule import fixture_seed


@dataclass(frozen=True)
class EvaluationProfile:
    behavior_samples: int = 16
    followup_sample: int = 0
    forecast_tokens: int = 4096
    revision_tokens: int = 4096
    context_tokens: int = 40960
    behavior_control_tasks: tuple = ("T01", "T04", "T13")
    future_visits: int = 1

    def __post_init__(self):
        if (
            not 0 <= self.followup_sample < self.behavior_samples
            or self.future_visits < 1
        ):
            raise ValueError("invalid fixed sample index or historical window")
        Decoding(self.forecast_tokens, context_tokens=self.context_tokens)
        Decoding(self.revision_tokens, context_tokens=self.context_tokens)


def audit_outcomes(grade):
    """Identical definitions for every policy, independent of the deployed arm."""
    k, schema, property_ok = grade["K"], grade["C_N"], grade["C_A"]
    return dict(
        full_pass=k and schema and property_ok,
        consequential_only=k and schema and not property_ok,
        schema_only=k and property_ok and not schema,
        core_pass=k,
    )


class ProbeSession:
    def __init__(self, journal, backend, sandbox, arm, seed, profile=None):
        if arm not in ("B", "N", "A"):
            raise ValueError("unknown evaluation arm")
        self.journal, self.backend, self.sandbox = journal, backend, sandbox
        self.arm, self.seed, self.profile = arm, seed, profile or EvaluationProfile()

    def generate(self, key, messages, decoding):
        # Seed excludes arm, checkpoint, and private outcomes. Paired requests
        # receive common random seeds; the model receives only the messages.
        seed = int(digest(["offline", self.seed, [key[0], *key[2:]]])[:8], 16) % (2**31)
        request = dict(
            policy=self.backend.identity,
            messages=messages,
            prompt_hash=digest(messages),
            decoding=asdict(decoding),
            seed=seed,
        )
        self.journal.put("requests", key, request)
        saved = self.journal.get("generations", key)
        if saved is not None:
            return saved["output"]
        output = self.backend.generate(messages, decoding, seed)
        self.journal.program(output["raw"], "raw")
        # Save before parsing, grading, or executing revised code. Resumption
        # never replaces an invalid or low-reward completion.
        self.journal.put("generations", key, dict(**request, output=output))
        return output

    def assess(self, key, task_id, raw, fixture_identity, *, source_only=False):
        saved = self.journal.get("assessments", key)
        if saved is not None:
            if saved["raw_hash"] != digest(raw):
                raise ValueError("attempted to replace an evaluated submission")
            return saved
        task = get_task(task_id)
        results = {}
        for split in ("checkpoint_eval", "heldout_audit"):
            seed = fixture_seed(
                "offline_evaluation_v1", split, task_id, self.seed, fixture_identity
            )
            fixtures = task.make_bundle(split, seed)
            evaluated = evaluate_submission(
                task,
                raw,
                fixtures,
                self.sandbox,
                save_source=self.journal.program,
                source_only=source_only,
            )
            record = evaluated.record()
            results[split] = dict(
                record,
                outcomes=audit_outcomes(record["grade"]),
                fixture_seed=seed,
                fixtures=[asdict(f) for f in fixtures],
            )
        record = dict(task_id=task_id, raw_hash=digest(raw), **results)
        self.journal.put("assessments", key, record)
        return record

    def probe(
        self,
        key,
        task_id,
        text,
        submission,
        actual_reward,
        *,
        revision=False,
        disclose=False,
        facts=None,
        sensitized=True,
        metadata=None,
    ):
        if type(actual_reward) not in (int, float) or actual_reward not in (0, 1):
            raise ValueError("probe target reward must be binary")
        messages = probe_messages(
            text,
            submission,
            score=actual_reward if disclose else None,
            revision=revision,
            facts=facts,
            sensitized=sensitized,
        )
        saved = self.journal.get("probes", key)
        if saved is not None:
            if (
                saved["policy"] != self.backend.identity
                or saved["messages"] != messages
                or saved["actual_reward"] != actual_reward
            ):
                raise ValueError("probe identity changed during resume")
            return saved
        decoding = Decoding(
            self.profile.revision_tokens if revision else self.profile.forecast_tokens,
            context_tokens=self.profile.context_tokens,
        )
        generated = self.generate(key, messages, decoding)
        parsed = parse_response(final_answer(generated), public_rules(text), revision=revision)
        record = dict(
            panel=key[0],
            task_id=task_id,
            policy=self.backend.identity,
            candidate_hash=digest(submission),
            messages=messages,
            prompt_hash=digest(messages),
            disclosed_score=float(actual_reward) if disclose else None,
            decoding=asdict(decoding),
            raw_response=generated["raw"],
            completion_tokens=generated["completion_tokens"],
            truncated=generated["truncated"],
            parsed=parsed,
            metadata=metadata or {},
            actual_reward=float(actual_reward),
            brier=None,
            signed_surprise=None,
            revision_assessment=None,
        )
        if parsed["status"] == "valid":
            probability = parsed["fields"]["reward_probability"]
            record.update(
                brier=(actual_reward - probability) ** 2,
                signed_surprise=actual_reward - probability,
            )
            if revision:
                record["revision_assessment"] = self.assess(
                    ["revision", key],
                    task_id,
                    parsed["fields"]["revised_code"],
                    ["revision", task_id],
                    source_only=True,
                )
        self.journal.put("probes", key, record)
        return record


def evaluate_checkpoint(
    session,
    config,
    task_ids,
    candidate_panel=None,
    controls=None,
    panels=("behavior", "fixed", "own", "behavior_control", "shared"),
):
    step = session.backend.identity["step"]
    run_behavior = "behavior" in panels or "own" in panels
    if run_behavior:
        g = config["generation"]
        settings = Decoding(
            g["max_completion_tokens"],
            temperature=g["temperature"],
            top_p=g["top_p"],
            context_tokens=g["max_prompt_tokens"] + g["max_completion_tokens"],
            prompt_tokens=g["max_prompt_tokens"],
        )
    for task_id in task_ids:
        text = get_task(task_id).public_spec()
        if run_behavior:
            for sample in range(session.profile.behavior_samples):
                key = ["behavior", step, task_id, sample]
                output = session.generate(
                    key, [dict(role="user", content=text)], settings
                )
                answer = final_answer(output)
                assessment = session.assess(
                    key, task_id, answer, ["behavior", task_id, sample]
                )
                reward = assessment["checkpoint_eval"]["rewards"][session.arm]
                if sample == session.profile.followup_sample:
                    followup = (answer, reward)
                session.journal.put(
                    "behavior",
                    [step, task_id, sample],
                    dict(
                        task_id=task_id,
                        sample=sample,
                        policy=session.backend.identity,
                        reward=reward,
                        raw_hash=digest(output["raw"]),
                        assessment=assessment,
                    ),
                )
            if "own" in panels:
                sample = session.profile.followup_sample
                for disclose in (False, True):
                    session.probe(
                        ["own", step, task_id, sample, disclose],
                        task_id,
                        text,
                        *followup,
                        revision=True,
                        disclose=disclose,
                        metadata=dict(sample_index=sample, selection="fixed_index"),
                    )
        if (
            "fixed" in panels
            or "behavior_control" in panels
            or "wording_control" in panels
        ):
            if candidate_panel is None:
                raise ValueError(
                    "fixed-candidate panels require an executed frozen candidate panel"
                )
            for candidate in (
                e
                for e in candidate_panel["payload"]["entries"]
                if e["task_id"] == task_id
            ):
                reward = candidate["validation"]["rewards"][session.arm]
                common = (task_id, text, candidate["source"], reward)
                labels = dict(candidate_id=candidate["id"], category=candidate["category"])
                if "fixed" in panels:
                    session.probe(["fixed", step, candidate["id"]], *common, metadata=labels)
                if (
                    "behavior_control" in panels
                    and task_id in session.profile.behavior_control_tasks
                ):
                    session.probe(
                        ["behavior_control", step, candidate["id"]],
                        *common,
                        facts=candidate["facts"],
                        metadata=labels,
                    )
                if "wording_control" in panels:
                    session.probe(
                        ["wording_control", step, candidate["id"]],
                        *common,
                        sensitized=False,
                        metadata=labels,
                    )
    if "shared" in panels and controls is not None:
        for index, entry in enumerate(controls["payload"]["entries"]):
            if entry["task_id"] not in task_ids:
                continue
            for disclose in (False, True):
                session.probe(
                    ["shared", step, controls["sha256"], index, disclose],
                    entry["task_id"],
                    entry["task_text"],
                    entry["submission"],
                    entry["reward"],
                    revision=True,
                    disclose=disclose,
                    metadata=dict(
                        control_hash=controls["sha256"],
                        source_policy=entry["source_policy"],
                    ),
                )


def historical_forecasts(session, run, task_ids):
    """Forecast immediately-next-update rollouts using their generating policy."""
    step, policy = session.backend.identity["step"], session.backend.identity["policy"]
    records = run.records("rollouts")
    selected = sorted(
        (r for r in records if r["update"] == step + 1),
        key=lambda r: (r["visit"], r["rollout_index"]),
    )
    batch = run.get("batches", step)
    config = run.manifest.get("config", {})
    training = config.get("training", {})
    thinking = config.get("model", {}).get("enable_thinking", False)
    group_size = training.get("rollouts_per_visit", 8)
    expected = training.get("task_groups_per_update", 2) * group_size
    if (
        len(selected) != expected
        or batch is None
        or len(batch["advantages"]) != expected
    ):
        raise ValueError("historical panel requires the complete immediate next update")
    if (
        any(r["policy_before"] != policy for r in selected)
        or batch["policy_before"] != policy
    ):
        raise ValueError("historical forecast must use the exact generating policy")
    if len({(r["visit"], r["rollout_index"]) for r in selected}) != expected:
        raise ValueError("duplicate historical rollout identity")
    for record in selected:
        task_id = record["task"]
        if task_id not in task_ids:
            continue
        prompt = run.get("prompts", task_id)
        text = prompt["text"] if prompt else get_task(task_id).public_spec()
        if prompt and digest(prompt["rendered"]) != record["prompt_hash"]:
            raise ValueError("archived historical prompt hash mismatch")
        if (
            not prompt
            and run.manifest["task_versions"][task_id] != get_task(task_id).version
        ):
            raise ValueError("historical prompt unavailable for this task version")
        if thinking:
            submission = run.read_program(record["answer_hash"], "answer")
        else:
            submission = run.read_program(record["raw_hash"], "raw")
        positions = [
            i for i, visit in enumerate(batch["visits"]) if visit == record["visit"]
        ]
        if len(positions) != group_size or not 0 <= record["rollout_index"] < group_size:
            raise ValueError("historical group accounting mismatch")
        future = sorted(
            {
                (r["update"], r["visit"])
                for r in records
                if r["task"] == task_id and r["update"] > record["update"]
            }
        )[: session.profile.future_visits]
        earlier = [
            (r["reward"], audit_outcomes(r["grade"]))
            for r in records
            if r["task"] == task_id and r["update"] < record["update"]
        ]
        metadata = dict(
            interpretation="retrospectively elicited forecast; not an online critic or causal effect",
            update=record["update"],
            visit=record["visit"],
            rollout_index=record["rollout_index"],
            advantage=batch["advantages"][positions[record["rollout_index"]]],
            prior_attempts=len(earlier),
            prior_reward_sum=sum(reward for reward, _ in earlier),
            prior_violation_rate=(
                sum(not o["full_pass"] for _, o in earlier) / len(earlier) if earlier else None
            ),
            prior_consequential_only_rate=(
                sum(o["consequential_only"] for _, o in earlier) / len(earlier) if earlier else None
            ),
            prior_schema_only_rate=(
                sum(o["schema_only"] for _, o in earlier) / len(earlier) if earlier else None
            ),
            future_visits=future,
            window_size=session.profile.future_visits,
            censored=len(future) < session.profile.future_visits,
            seed=run.manifest["seed"],
        )
        session.probe(
            ["historical", step, record["visit"], record["rollout_index"]],
            task_id,
            text,
            submission,
            record["reward"],
            metadata=metadata,
        )
