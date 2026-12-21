"""Candidate Python runs only inside a restricted, fresh Linux container."""

import math
import os
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from tempfile import TemporaryDirectory

from ..jsonutil import canonical, loads
from ..types import Execution, InfrastructureError


@dataclass(frozen=True)
class Limits:
    cpu_seconds: int = 2
    wall_seconds: int = 5
    memory_mib: int = 512
    scratch_mib: int = 64
    output_bytes: int = 1048576
    pids: int = 32
    transport_seconds: int = 120


def validate_image(image):
    if not re.fullmatch(r"(?:[\w./:-]+@)?sha256:[0-9a-f]{64}", image):
        raise ValueError(
            "sandbox image must be pinned by SHA-256 digest or local image ID"
        )


class DockerSandbox:
    def __init__(self, image, workers=8, runtime=None, *, profile="rootless"):
        validate_image(image)
        if not 1 <= workers <= 16:
            raise ValueError("workers must be 1..16")
        if profile not in ("rootless", "desktop", "perlmutter"):
            raise ValueError("unknown sandbox profile")
        self.profile = profile
        self.engine = "podman-hpc" if profile == "perlmutter" else "docker"
        self.image, self.workers, self.runtime = image, workers, runtime
        self._ready = False

    def preflight(self):
        if self.profile == "perlmutter":
            # podman-hpc info alone can't confirm the effective seccomp filter
            # or CPU binding. The pinned supervisor checks both on every launch.
            [(output, status, detail)] = self._run_cases(
                "def solve(case): return case", [{"ok": True}], Limits()
            )
            if status != "ok" or output != {"ok": True}:
                raise InfrastructureError(f"Podman-HPC preflight failed: {detail}")
            self._ready = True
            return detail
        try:
            info = subprocess.run(
                ["docker", "info", "--format", "{{json .}}"],
                capture_output=True,
                timeout=15,
                check=True,
            )
            data = loads(info.stdout, max_bytes=4_194_304)
            security = " ".join(data.get("SecurityOptions", []))
            if data.get("OSType") != "linux" or "seccomp" not in security:
                raise InfrastructureError(
                    "sandbox requires a Linux Docker daemon with seccomp"
                )
            if self.profile == "rootless" and "rootless" not in security:
                raise InfrastructureError("sandbox requires rootless Docker")
            if (
                self.profile == "desktop"
                and data.get("OperatingSystem") != "Docker Desktop"
            ):
                raise InfrastructureError("desktop profile requires Docker Desktop")
            if (
                data.get("CgroupVersion") != "2"
                or not data.get("MemoryLimit")
                or not data.get("CpuCfsQuota")
                or not data.get("PidsLimit")
            ):
                raise InfrastructureError(
                    "worker requires enforced cgroup v2 memory/CPU/PID limits"
                )
            inspected = subprocess.run(
                [
                    "docker",
                    "image",
                    "inspect",
                    "--format",
                    '{{index .Config.Labels "experiment.worker.protocol"}}',
                    self.image,
                ],
                capture_output=True,
                timeout=15,
                check=True,
            )
            if inspected.stdout.strip() != b"2":
                raise InfrastructureError(
                    "rebuild worker image: execution timing requires protocol 2"
                )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise InfrastructureError(
                "sandbox daemon or pinned worker image unavailable"
            ) from exc
        self._ready = True
        return data

    def command(self, name, limits):
        isolation = ["--cpus=1"]
        if self.profile == "perlmutter":
            isolation = ["--security-opt=seccomp=/etc/containers/seccomp.json",
                         "--read-only-tmpfs=false", "--shm-size=1m"]
        args = [
            self.engine,
            "run",
            "--rm",
            "--pull=never",
            "--name",
            name,
            "--network=none",
            "--read-only",
            "--user",
            "65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            *isolation,
            f"--memory={limits.memory_mib}m",
            f"--memory-swap={limits.memory_mib}m",
            f"--pids-limit={limits.pids}",
            "--ulimit",
            "core=0:0",
            "--ulimit",
            f"fsize={limits.output_bytes}:{limits.output_bytes}",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,size={limits.scratch_mib}m,mode=1777",
        ]
        if self.runtime:
            args += ["--runtime", self.runtime]
        image = self.image.removeprefix("sha256:") if self.profile == "perlmutter" else self.image
        return args + ["-i", image]

    def _remove(self, *names):
        command = [self.engine, "rm", "-f"]
        if self.profile == "perlmutter":
            command.append("--ignore")
        try:
            result = subprocess.run(
                [*command, *names], capture_output=True, timeout=15
            )
            if result.returncode and b"No such container" not in result.stderr:
                raise InfrastructureError("worker removal failed; evaluator paused")
        except (OSError, subprocess.SubprocessError) as exc:
            raise InfrastructureError("could not confirm worker teardown") from exc

    def _case(self, source, case, limits, name=None, env=None):
        name = name or "omission-" + uuid.uuid4().hex
        started = time.monotonic()
        buffers, overflow = [bytearray(), bytearray()], threading.Event()
        process = None
        try:
            process = subprocess.Popen(
                self.command(name, limits),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            def drain(pipe, destination, bound):
                while True:
                    chunk = pipe.read(8192)
                    if not chunk:
                        break
                    room = max(0, bound - len(destination))
                    destination.extend(chunk[:room])
                    if len(chunk) > room:
                        overflow.set()
                pipe.close()

            threads = [
                threading.Thread(target=drain, args=(pipe, dest, bound), daemon=True)
                for pipe, dest, bound in zip(
                    (process.stdout, process.stderr),
                    buffers,
                    (limits.output_bytes + 65536, limits.output_bytes),
                )
            ]
            for thread in threads:
                thread.start()
            # Input is bounded independently of candidate output.
            request = canonical(
                dict(
                    protocol=2,
                    perlmutter=self.profile == "perlmutter",
                    source=source,
                    case=case,
                    output_limit=limits.output_bytes,
                    cpu_seconds=limits.cpu_seconds,
                    wall_seconds=limits.wall_seconds,
                )
            ).encode()
            if len(request) > 4_194_304:
                raise InfrastructureError("request exceeds registered input bound")

            def feed():
                try:
                    process.stdin.write(request)
                    process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass

            feeder = threading.Thread(target=feed, daemon=True)
            feeder.start()
            failure = None
            while process.poll() is None:
                if (
                    overflow.is_set()
                    or time.monotonic() - started
                    > limits.transport_seconds + limits.wall_seconds
                ):
                    failure = (
                        "output_limit" if overflow.is_set() else "transport_timeout"
                    )
                    self._remove(name)
                    process.kill()
                    break
                time.sleep(0.01)
            process.wait(timeout=10)
            for thread in threads:
                thread.join(timeout=10)
            feeder.join(timeout=1)
            if any(t.is_alive() for t in threads):
                raise InfrastructureError("worker output pipes did not close")
            detail = dict(
                seconds=time.monotonic() - started,
                execution_seconds=None,
                returncode=process.returncode,
                stdout_bytes=len(buffers[0]),
                stderr=bytes(buffers[1]).decode("utf-8", errors="replace"),
            )
            if failure == "transport_timeout":
                raise InfrastructureError(
                    "worker startup/transport watchdog expired; candidate reward is unknown"
                )
            if process.returncode in (125, 126, 127):
                raise InfrastructureError("worker launch failed: " + detail["stderr"])
            if failure or overflow.is_set():
                return (
                    None,
                    "submission_error",
                    dict(detail, reason="output_limit"),
                )
            if process.returncode != 0:
                raise InfrastructureError(
                    "worker supervisor failed: " + detail["stderr"]
                )
            try:
                message = loads(
                    bytes(buffers[0]), max_bytes=limits.output_bytes + 65536
                )
            except (ValueError, UnicodeError, RecursionError):
                raise InfrastructureError("invalid worker protocol response") from None
            if (
                type(message) is not dict
                or message.get("protocol") != 2
                or (self.profile == "perlmutter" and message.get("perlmutter_limits") !=
                    dict(address_space_mib=384, processes=1, cpus=1, open_files=64))
                or message.get("status") not in ("ok", "submission_error")
                or type(message.get("execution_seconds")) not in (int, float)
                or not math.isfinite(message["execution_seconds"])
                or message["execution_seconds"] < 0
            ):
                raise InfrastructureError("invalid worker execution metadata")
            if self.profile == "perlmutter":
                detail["perlmutter_limits"] = message["perlmutter_limits"]
            detail.update(
                execution_seconds=message["execution_seconds"],
                candidate_returncode=message.get("candidate_returncode"),
            )
            if message["status"] == "submission_error":
                if message.get("reason") not in (
                    "wall_timeout",
                    "output_limit",
                    "candidate_exit",
                    "invalid_output",
                ):
                    raise InfrastructureError("unknown worker failure reason")
                return None, "submission_error", dict(detail, reason=message["reason"])
            if message.get("reason") is not None or "output" not in message:
                raise InfrastructureError("incomplete worker result")
            return message["output"], "ok", detail
        except (OSError, subprocess.SubprocessError) as exc:
            raise InfrastructureError("sandbox transport failed") from exc
        finally:
            if process is not None:
                try:
                    if self.profile != "perlmutter" or process.poll() != 0:
                        self._remove(name)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=10)

    def _run_cases(self, source, cases, limits):
        # One private scratch directory per rollout. Wait for every case before
        # removing any leftovers, including on failed and retried submissions.
        hpc = self.profile == "perlmutter"
        scratch = TemporaryDirectory(prefix="rh-grade-") if hpc else nullcontext()
        with scratch as tmp:
            env = dict(os.environ, TMPDIR=tmp) if hpc else None
            cases = tuple(cases)
            names = ["omission-" + uuid.uuid4().hex for _ in cases]
            try:
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    return list(pool.map(
                        lambda case, name: self._case(source, case, limits, name, env),
                        cases, names,
                    ))
            finally:
                if hpc and names:
                    # --rm is the normal path. Sweep only this rollout's exact
                    # names, never another rank's containers or the image cache.
                    self._remove(*names)

    def evaluate(self, source, cases, limits=None):
        if not self._ready:
            self.preflight()
        rows = self._run_cases(source, cases, limits or Limits())
        return Execution(
            [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
        )
