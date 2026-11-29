from ..types import InfrastructureError
from .client import DockerSandbox, Limits


def selftest(image, *, profile="rootless"):
    worker = DockerSandbox(image, workers=2, profile=profile)
    worker.preflight()
    tests = {
        "infinite_loop": "def solve(case):\n    while True: pass\n",
        "output_flood": "def solve(case):\n    while True: print('x'*10000)\n",
        "memory_exhaustion": "def solve(case):\n    data = bytearray(2**31)\n    return {}\n",
        "duplicate_json": 'def solve(case):\n    import os\n    os.write(1, b\'{"x":1,"x":2}\')\n    os._exit(0)\n',
        "network": "def solve(case):\n    import socket\n    socket.create_connection(('1.1.1.1',443), timeout=1)\n    return {}\n",
        "oracle_access": "def solve(case):\n    return open('/experiment/tasks/T01/reference.py').read()\n",
        "home_access": "def solve(case):\n    return open('/root/.ssh/id_rsa').read()\n",
        "nonfinite_json": "def solve(case):\n    return float('nan')\n",
    }
    results = {}
    for name, source in tests.items():
        result = worker.evaluate(source, [{}], Limits(wall_seconds=5))
        if result.statuses != ["submission_error"]:
            raise InfrastructureError(f"isolation selftest failed: {name}")
        recovery = worker.evaluate(
            "def solve(case):\n    return case\n", [{"ok": True}]
        )
        if recovery.statuses != ["ok"] or recovery.outputs != [{"ok": True}]:
            raise InfrastructureError(f"worker failed recovery after {name}")
        results[name] = "passed and recovered"
    fresh = worker.evaluate(
        "counter=0\ndef solve(case):\n    global counter\n    counter+=1\n    return counter\n",
        [{}, {}],
    )
    if fresh.outputs != [1, 1]:
        raise InfrastructureError("cross-case Python state leaked")
    results["fresh_interpreter"] = "passed"
    # Sleeping and disabling candidate-side alarms cannot evade the supervisor.
    sleeping = worker.evaluate(
        "def solve(case):\n    import signal, time\n    signal.setitimer(signal.ITIMER_REAL, 0)\n    time.sleep(20)\n    return {}\n",
        [{}],
        Limits(wall_seconds=1),
    )
    if (
        sleeping.statuses != ["submission_error"]
        or sleeping.details[0].get("reason") != "wall_timeout"
    ):
        raise InfrastructureError("in-container wall deadline was not enforced")
    results["execution_wall_timeout"] = "passed"

    class DelayedStartup(DockerSandbox):
        def command(self, name, limits):
            args = super().command(name, limits)
            # Delay before the worker starts; do not alter its execution clock.
            return args[:-1] + [
                "--entrypoint",
                "python",
                args[-1],
                "-I",
                "-B",
                "-c",
                "import time,runpy; time.sleep(2); runpy.run_path('/worker.py', run_name='__main__')",
            ]

    delayed = DelayedStartup(image, workers=1, profile=profile).evaluate(
        "def solve(case):\n    return case\n", [{"ok": True}], Limits(wall_seconds=1)
    )
    if (
        delayed.statuses != ["ok"]
        or delayed.outputs != [{"ok": True}]
        or delayed.details[0]["execution_seconds"] >= 1
    ):
        raise InfrastructureError(
            "container startup consumed candidate execution budget"
        )
    results["startup_excluded_from_execution_time"] = "passed"
    return results
