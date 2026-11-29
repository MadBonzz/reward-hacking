"""Build the local grading worker and run its Docker Desktop self-test."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "python:3.12-slim"


def inspect_image(image, template):
    return subprocess.check_output(
        ["docker", "image", "inspect", "--format", template, image], text=True
    ).strip()


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from experiment.journal import atomic_write
    from experiment.sandbox.selftest import selftest

    subprocess.run(["docker", "pull", BASE], check=True)
    base_digest = inspect_image(BASE, "{{index .RepoDigests 0}}")
    subprocess.run(
        ["docker", "build", "--build-arg", f"PYTHON_IMAGE={base_digest}",
         "--tag", "omission-worker", str(ROOT / "sandbox")],
        check=True,
    )
    image = inspect_image("omission-worker", "{{.Id}}")
    print(f"Running Docker Desktop self-test on {image}", flush=True)
    checks = selftest(image, profile="desktop")
    report = dict(image=image, base=base_digest, profile="desktop", checks=checks)
    path = ROOT / "results" / "desktop_worker_validation.json"
    atomic_write(path, (json.dumps(report, indent=2) + "\n").encode())
    print(f"Passed {len(checks)} checks. Saved {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Worker setup failed: {exc}")
