"""Linux container supervisor; candidate code runs in a separate bounded child."""

import json
import os
import resource
import select
import signal
import sys
import time
import traceback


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
    # Input transfer and container/Python startup have already completed.
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        candidate(request, write_fd)
        os._exit(1)
    os.close(write_fd)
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
    sys.stdout.write(
        json.dumps(execute(request), allow_nan=False, separators=(",", ":"))
    )


if __name__ == "__main__":
    main()
