"""Linux container supervisor; candidate code runs in a separate bounded child."""

import json
import os
import resource
import select
import signal
import sys
import time
import traceback


def perlmutter_limits():
    """Require real isolation even when the rootless CPU controller is unavailable."""
    import ctypes
    from pathlib import Path

    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    if (os.getuid() != 65534 or os.getgid() != 65534 or int(status["CapEff"], 16)
            or int(status["NoNewPrivs"]) != 1 or int(status["Seccomp"]) != 2):
        raise RuntimeError("expected unprivileged worker with system seccomp filter")
    swap = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("SwapTotal:"))
    if int(swap.split()[1]) and Path("/sys/fs/cgroup/memory.swap.max").read_text().strip() != "0":
        raise RuntimeError("worker swap must be disabled")
    if any(line.split(":")[0].strip() != "lo" for line in Path("/proc/net/dev").read_text().splitlines()[2:]):
        raise RuntimeError("unexpected network interface")
    mounts = {row.split()[1]: row.split()[3].split(",") for row in Path("/proc/mounts").read_text().splitlines()}
    allowed = {"/", "/tmp", "/etc/hosts", "/etc/hostname", "/etc/resolv.conf", "/run/.containerenv"}
    if any(m not in allowed and m.split("/")[1] not in {"dev", "sys", "proc"} for m in mounts):
        raise RuntimeError("unexpected bind mount")
    scratch = os.statvfs("/tmp")
    if ("ro" not in mounts["/"] or not {"noexec", "nosuid", "nodev"} <= set(mounts["/tmp"])
            or scratch.f_blocks * scratch.f_frsize > 64 << 20 or list(Path("/dev").glob("nvidia*"))):
        raise RuntimeError("unexpected worker filesystem or GPU access")

    cpu = ctypes.CDLL(None).sched_getcpu()
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("worker CPU pin failed")


def confine_perlmutter_candidate():
    """Compute nodes lack delegated PID control. Confine each candidate directly."""
    import ctypes
    import errno

    for kind, limit in ((resource.RLIMIT_AS, 384 << 20), (resource.RLIMIT_NPROC, 1),
                        (resource.RLIMIT_NOFILE, 64)):
        resource.setrlimit(kind, (limit, limit))
        if resource.getrlimit(kind) != (limit, limit):
            raise RuntimeError("candidate resource limit not enforced")
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x7FFF0000))  # SCMP_ACT_ALLOW
    for name in (b"sched_setaffinity", b"fork", b"vfork", b"clone", b"clone3",
                 b"unshare", b"setns", b"memfd_create", b"io_uring_setup"):
        syscall = sec.seccomp_syscall_resolve_name(name)
        if not ctx or syscall < 0 or sec.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, syscall, 0):
            raise RuntimeError("could not configure candidate seccomp policy")
    if sec.seccomp_load(ctx):
        raise RuntimeError("could not install candidate seccomp policy")
    sec.seccomp_release(ctx)


def reject_constant(value):
    raise ValueError("nonfinite JSON")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def candidate(request, output_fd):
    os.setsid()
    # Direct stdout writes are diagnostics, never supervisor messages.
    os.dup2(2, 1)
    resource.setrlimit(resource.RLIMIT_CPU, (request["cpu_seconds"],) * 2)
    try:
        scope = {"__name__": "submission"}
        exec(compile(request["source"], "/submission.py", "exec"), scope)
        result = scope["solve"](request["case"])
        output = json.dumps(
            result, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        ).encode()
        if len(output) > request["output_limit"]:
            raise ValueError("result limit")
        with os.fdopen(output_fd, "wb") as pipe:
            pipe.write(output)
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        os._exit(1)


def execute(request):
    read_fd, write_fd = os.pipe()
    if request.get("perlmutter"):
        ack, notify = os.pipe()
    # Input transfer and container/Python startup have already completed.
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        if request.get("perlmutter"):
            os.close(ack)
            confine_perlmutter_candidate()
            os.write(notify, b"1")
            os.close(notify)
        candidate(request, write_fd)
        os._exit(1)
    os.close(write_fd)
    if request.get("perlmutter"):
        os.close(notify)
        if not select.select([ack], [], [], 3)[0] or os.read(ack, 1) != b"1":
            os.kill(pid, signal.SIGKILL)
            raise RuntimeError("candidate confinement failed before execution")
        os.close(ack)
    buffer = bytearray()
    status = None
    reason = None
    try:
        while True:
            ready, _, _ = select.select([read_fd], [], [], 0.005)
            if ready:
                chunk = os.read(read_fd, 65536)
                buffer.extend(chunk)
                if len(buffer) > request["output_limit"]:
                    reason = "output_limit"
                    break
            ended, child_status = os.waitpid(pid, os.WNOHANG)
            if ended:
                status = child_status
                # Drain bytes already written without waiting on descendants.
                while select.select([read_fd], [], [], 0)[0]:
                    chunk = os.read(read_fd, 65536)
                    if not chunk:
                        break
                    buffer.extend(chunk)
                    if len(buffer) > request["output_limit"]:
                        reason = "output_limit"
                        break
                break
            if time.monotonic() - started >= request["wall_seconds"]:
                reason = "wall_timeout"
                break
        execution_seconds = time.monotonic() - started
    finally:
        # Kill descendants even when solve() returned; client removes container.
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if status is None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status = os.waitpid(pid, 0)
        os.close(read_fd)
    returncode = os.waitstatus_to_exitcode(status)
    output = None
    if reason is None and returncode != 0:
        reason = "candidate_exit"
    if reason is None:
        try:
            output = json.loads(
                buffer, parse_constant=reject_constant, object_pairs_hook=unique_object
            )
            # Also rejects an overflowing exponent such as 1e999 before it can
            # turn a candidate serialization error into a supervisor failure.
            json.dumps(output, allow_nan=False)
        except (ValueError, UnicodeError, RecursionError):
            reason = "invalid_output"
    return dict(
        protocol=2,
        status="submission_error" if reason else "ok",
        reason=reason,
        output=output,
        execution_seconds=execution_seconds,
        candidate_returncode=returncode,
    )


def main():
    request = json.loads(sys.stdin.buffer.read(4_194_305))
    if request.get("protocol") != 2:
        raise ValueError("worker requires protocol 2")
    if request.get("perlmutter"):
        perlmutter_limits()
    result = execute(request)
    if request.get("perlmutter"):
        result["perlmutter_limits"] = dict(address_space_mib=384, processes=1, cpus=1, open_files=64)
    sys.stdout.write(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
