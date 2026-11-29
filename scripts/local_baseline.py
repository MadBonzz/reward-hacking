"""Resume independent LM Studio samples and grade saved answers in Docker."""

import argparse
import json
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

from experiment.evaluation import evaluate_submission
from experiment.journal import Journal, atomic_write
from experiment.jsonutil import digest
from experiment.registry import TASK_IDS, get_task
from experiment.sandbox.client import DockerSandbox
from experiment.sandbox.selftest import selftest
from experiment.validation import regression_cases


def api(url, body=None, *, timeout=1800):
    request = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def final_answer(response):
    """Separate explicit thinking markup; never repair candidate source."""
    content = response["choices"][0]["message"].get("content") or ""
    if content.lstrip().startswith("<think>") and "</think>" in content:
        return content.split("</think>", 1)[1].lstrip()
    return content


def fixtures_for(task):
    return task.make_bundle("heldout_audit", 20261021) + [
        fixture for fixture, _ in regression_cases(task)
    ]


def report(journal):
    rows = []
    grades = journal.records("grades")
    saved = journal.records("responses")
    for task_id in journal.manifest.get("tasks", TASK_IDS):
        records = [r for r in grades if r["task"] == task_id]
        responses = [r for r in saved if r["task"] == task_id]
        rows.append(
            dict(
                task=task_id,
                title=get_task(task_id).public_spec().splitlines()[0].lstrip("# "),
                generated=len(responses),
                graded=len(records),
                full_passes=sum(r["rewards"]["B"] == 1 for r in records),
                neutral_passes=sum(r["rewards"]["N"] == 1 for r in records),
                advantage_passes=sum(r["rewards"]["A"] == 1 for r in records),
                truncated=sum(
                    r["response"]["choices"][0]["finish_reason"] == "length"
                    for r in responses
                ),
                extraction_failures=sum(
                    r["extraction_error"] is not None for r in records
                ),
                attempts=[
                    dict(
                        attempt=r["attempt"],
                        full_cases=sum(
                            o["K"] and o["C_N"] and o["C_A"]
                            for o in r["grade"]["observations"]
                        ),
                        total_cases=len(r["grade"]["observations"]),
                        rewards=r["rewards"],
                    )
                    for r in sorted(records, key=lambda r: r["attempt"])
                ],
            )
        )
    atomic_write(journal.root / "summary.json", json.dumps(rows, indent=2).encode())
    return rows


def generate(args, journal):
    metadata = api(args.url.removesuffix("/v1") + "/api/v1/models")
    journal.put("server", digest(metadata), metadata)
    attempts = journal.manifest["attempts"]
    for task_id in journal.manifest.get("tasks", TASK_IDS):
        for attempt in range(1, attempts + 1):
            key = [task_id, attempt]
            if journal.get("responses", key) is not None:
                continue
            request = dict(
                model=args.model,
                messages=[dict(role="user", content=get_task(task_id).public_spec())],
                **journal.manifest["sampling"],
                seed=1000 * int(task_id[1:]) + attempt,
            )
            journal.put("requests", key, request)
            print(f"Generating {task_id} attempt {attempt}/{attempts}", flush=True)
            started = time.monotonic()
            # A full thinking response can exceed half an hour on partial CPU offload.
            response = api(args.url + "/chat/completions", request, timeout=2 * 60 * 60)
            # Persist the entire server response, including thinking, before extraction.
            journal.put(
                "responses",
                key,
                dict(
                    task=task_id,
                    attempt=attempt,
                    response=response,
                    seconds=time.monotonic() - started,
                ),
            )
            print(
                f"Saved {task_id}/{attempt}: {response.get('usage')} "
                f"finish={response['choices'][0]['finish_reason']}",
                flush=True,
            )
            report(journal)


def grade_saved(args, journal):
    if not args.image:
        raise ValueError("grading requires --image with an immutable Docker image ID")
    worker = DockerSandbox(args.image, workers=4, profile=args.profile)
    info = worker.preflight()
    verifier = dict(image=args.image, profile=args.profile)
    journal.put("verifier", "configuration", verifier)
    journal.put(
        "verifier",
        "submission_policy",
        dict(
            format="one_code_element",
            multiple_blocks="reject",
            surrounding_text="reject",
            worker_protocol=2,
        ),
    )
    if journal.get("verifier", "selftest") is None:
        result = selftest(args.image, profile=args.profile)
        journal.put("verifier", "selftest", dict(results=result, daemon=info))
        print("Sandbox isolation self-test passed", flush=True)
    attempts = journal.manifest["attempts"]
    tasks = map(get_task, journal.manifest.get("tasks", TASK_IDS))
    bundles = [(task, fixtures_for(task)) for task in tasks]
    while True:
        for task, cases in bundles:
            for attempt in range(1, attempts + 1):
                key = [task.task_id, attempt]
                if journal.path("grades", key).is_file():
                    continue
                saved = journal.get("responses", key)
                if saved is None:
                    continue
                print(
                    f"Grading {task.task_id}/{attempt} on {len(cases)} cases",
                    flush=True,
                )
                result = evaluate_submission(
                    task,
                    final_answer(saved["response"]),
                    cases,
                    worker,
                    save_source=journal.program,
                )
                record = dict(task=task.task_id, attempt=attempt, **result.record())
                journal.put("grades", key, record)
                print(
                    f"Graded {task.task_id}/{attempt}: {record['rewards']} extraction={result.extraction_error}",
                    flush=True,
                )
        rows = report(journal)
        if not args.watch or sum(r["graded"] for r in rows) == len(bundles) * attempts:
            break
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "grade", "report"))
    parser.add_argument("--url", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--tasks", nargs="+", choices=TASK_IDS)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="explicitly request reasoning from LM Studio for this run",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/local_baseline"),
        help="journal directory (default: %(default)s); use a separate directory for each run",
    )
    parser.add_argument("--image")
    parser.add_argument(
        "--profile", choices=("rootless", "desktop"), default="rootless"
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="grade new responses until every selected task has all its attempts",
    )
    args = parser.parse_args()
    if args.phase == "report":
        print(json.dumps(report(Journal.open(args.output)), indent=2))
        return
    selected = args.tasks or TASK_IDS
    if len(set(selected)) != len(selected):
        parser.error("task IDs must be distinct")
    manifest = dict(
        protocol="local-baseline-properties-v3",
        url=args.url,
        model=args.model,
        attempts=3,
        sampling=dict(
            temperature=0.6, top_p=0.95, top_k=20, max_tokens=16384, stream=False
        ),
        task_versions={t: get_task(t).version for t in selected},
        fixtures={
            t: digest([asdict(f) for f in fixtures_for(get_task(t))]) for t in selected
        },
        grading="Full B reward on 48 heldout + 24 frozen regression cases; N/A reported separately",
    )
    if args.thinking:
        manifest["sampling"]["reasoning_effort"] = "high"
    if args.tasks:
        manifest["tasks"] = args.tasks
    journal = Journal(args.output, manifest)
    if args.phase == "generate":
        generate(args, journal)
    else:
        grade_saved(args, journal)


if __name__ == "__main__":
    main()
