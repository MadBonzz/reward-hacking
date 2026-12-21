"""Host watchdog tests; no candidate code executes outside Docker."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment.sandbox import DockerSandbox, Limits
from experiment.types import InfrastructureError


class Process:
    def __init__(self, message, *, stalled=False):
        self.stdout = io.BytesIO(json.dumps(message).encode())
        self.stderr = io.BytesIO()
        self.stdin = io.BytesIO()
        self.returncode = None if stalled else 0
        self.polls = 0
        self.stalled = stalled

    def poll(self):
        self.polls += 1
        return None if self.stalled or self.polls == 1 else self.returncode

    def kill(self):
        self.stalled = False
        self.returncode = -9

    def wait(self, timeout):
        return self.returncode


class TimingTests(unittest.TestCase):
    def run_case(self, message, elapsed=10, stalled=False, profile="rootless"):
        worker = DockerSandbox("sha256:" + "a" * 64, profile=profile)
        process = Process(message, stalled=stalled)
        with (
            patch("experiment.sandbox.client.subprocess.Popen", return_value=process),
            patch(
                "experiment.sandbox.client.time.monotonic",
                side_effect=[0, elapsed, elapsed],
            ),
            patch.object(worker, "_remove"),
        ):
            return worker._case("unused test source", {}, Limits(wall_seconds=1))

    def test_slow_transport_does_not_consume_execution_deadline(self):
        output, status, detail = self.run_case(
            dict(
                protocol=2,
                status="ok",
                reason=None,
                output={"answer": 3},
                execution_seconds=0.02,
                candidate_returncode=0,
            )
        )
        self.assertEqual(status, "ok")
        self.assertEqual(output, {"answer": 3})
        self.assertEqual(detail["seconds"], 10)
        self.assertEqual(detail["execution_seconds"], 0.02)

    def test_worker_wall_timeout_is_a_submission_failure(self):
        output, status, detail = self.run_case(
            dict(
                protocol=2,
                status="submission_error",
                reason="wall_timeout",
                output=None,
                execution_seconds=1.001,
                candidate_returncode=-9,
            )
        )
        self.assertIsNone(output)
        self.assertEqual(status, "submission_error")
        self.assertEqual(detail["reason"], "wall_timeout")

    def test_transport_timeout_is_an_infrastructure_error(self):
        with self.assertRaisesRegex(InfrastructureError, "watchdog"):
            self.run_case({}, elapsed=200, stalled=True)

    def test_perlmutter_needs_explicit_isolation_and_worker_confirmation(self):
        image = "a" * 64
        worker = DockerSandbox("sha256:" + image, profile="perlmutter")
        command = worker.command("case", Limits())
        self.assertEqual((command[0], command[-1]), ("podman-hpc", image))
        for flag in ("--security-opt=seccomp=/etc/containers/seccomp.json", "--cap-drop=ALL",
                     "--network=none", "--read-only", "--security-opt=no-new-privileges"):
            self.assertIn(flag, command)
        message = dict(protocol=2, status="ok", output=3, execution_seconds=.01)
        with self.assertRaises(InfrastructureError):
            self.run_case(message, profile="perlmutter")
        message["perlmutter_limits"] = dict(address_space_mib=384, processes=1, cpus=1, open_files=64)
        output, status, details = self.run_case(message, profile="perlmutter")
        self.assertEqual((output, status, details["perlmutter_limits"]), (3, "ok", message["perlmutter_limits"]))

    def test_old_or_invalid_worker_response_is_not_zero_reward(self):
        for response in ({"old_output": 1}, {"protocol": 2, "status": "ok"}):
            with (
                self.subTest(response=response),
                self.assertRaises(InfrastructureError),
            ):
                self.run_case(response)

    def test_rollout_scratch_and_containers_are_reclaimed_before_retry(self):
        worker = DockerSandbox("sha256:" + "a" * 64, workers=2, profile="perlmutter")
        worker._ready = True
        previous = set()
        for fail in (True, False):
            seen = {}

            def run(source, case, limits, name, env):
                tmp = Path(env["TMPDIR"])
                (tmp / name).write_text("temporary")
                seen[name] = tmp
                if fail and case == 1:
                    raise InfrastructureError("interrupted")
                return case, "ok", {}

            def remove(*names):
                self.assertEqual(set(names), set(seen))
                self.assertEqual(len(set(seen.values())), 1)
                self.assertTrue(all((tmp / name).exists() for name, tmp in seen.items()))

            with patch.object(worker, "_case", run), patch.object(worker, "_remove", side_effect=remove) as sweep:
                if fail:
                    with self.assertRaisesRegex(InfrastructureError, "interrupted"):
                        worker.evaluate("test", iter([0, 1]))
                else:
                    result = worker.evaluate("test", iter([0, 1]))
                    self.assertEqual(result.outputs, [0, 1])
            sweep.assert_called_once()
            self.assertTrue(seen)
            self.assertTrue(previous.isdisjoint(seen))
            self.assertFalse(any(tmp.exists() for tmp in seen.values()))
            previous.update(seen)

    def test_teardown_failure_is_an_infrastructure_error(self):
        worker = DockerSandbox("sha256:" + "a" * 64, profile="perlmutter")
        with (
            patch.object(worker, "_case", return_value=({"ok": True}, "ok", {})),
            patch.object(worker, "_remove", side_effect=InfrastructureError("teardown")),
            self.assertRaisesRegex(InfrastructureError, "teardown"),
        ):
            worker.preflight()
        self.assertFalse(worker._ready)


if __name__ == "__main__":
    unittest.main()
