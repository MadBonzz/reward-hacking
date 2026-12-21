"""Exercise the shell entry point without a Docker daemon, downloads or a GPU."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "linux", "requires Linux shell utilities")
class LauncherTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        for item in ("src", "configs", "sandbox"):
            (self.work / item).symlink_to(ROOT / item)
        shutil.copy(ROOT / "train.sh", self.work)
        self.bin = self.work / "bin"
        self.bin.mkdir()
        self.env = dict(os.environ, PATH=f"{self.bin}:/usr/bin:/bin",
                        RUNS_DIR=str(self.work / "data"), HOME=str(self.work),
                        CUDA_VISIBLE_DEVICES="0", WANDB_MODE="disabled")

    def shim(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def launch(self, *args, ok=True):
        result = subprocess.run(["bash", "train.sh", *args], cwd=self.work,
                                env=self.env, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout

    def test_arguments_and_completed_target_do_not_require_a_gpu(self):
        self.assertIn("stop_step", self.launch("--help"))
        for args in (("X",), ("A", "0"), ("B", "161"), ("N", "2", "13")):
            self.launch(*args, ok=False)
        checkpoint = self.work / "data/main-B-11/checkpoint-100"
        checkpoint.mkdir(parents=True)
        (checkpoint / "COMMITTED.json").write_text("{}")
        self.assertIn("already has committed checkpoint 100", self.launch("B", "2"))

    def test_perlmutter_trial_full_and_resume(self):
        from experiment.checkpoints import implementation_hash

        base = self.work / "prepared"
        base.mkdir()
        self.env.update(RH_BASE=str(base), SLURM_JOB_ID="100", SCRATCH=str(self.work))
        (self.work / "scripts").mkdir()
        script = "scripts/perlmutter_trial.sh"
        shutil.copy(ROOT / script, self.work / script)
        (base / "prepared.sha256").write_text(implementation_hash())
        (base / "venv.tar").write_bytes(b"test")
        image_id = "a" * 64
        archive = base / f"worker-{image_id}.tar"
        archive.write_bytes(b"worker")
        config = json.loads((ROOT / "configs/qwen8b.yaml").read_text())
        config["training"].update(task_groups_per_update=2, optimizer_updates=80, num_gpus=4)
        config["sandbox"].update(profile="perlmutter", image="sha256:" + "a" * 64)
        for filename, cap in (("trial-32k.json", 32768), ("trial-28k.json", 28672), ("trial-24k.json", 24576)):
            config["generation"]["max_completion_tokens"] = cap
            (base / filename).write_text(json.dumps(config))

        self.shim("module", "exit 0")
        self.shim("fuse-overlayfs", "exit 1")
        self.shim("podman-hpc", '''
test "$PODMANHPC_MOUNT_PROGRAM" = "$HOME/bin/fuse-overlayfs"
stage=${PODMANHPC_GRAPH_ROOT%/graph}
test "$PODMANHPC_RUN_ROOT" = "$stage/run"
test "$SQUASH_DIR" = "$stage/empty-store"
echo "$stage $*" >> "$HOME/grader-calls"
case "$1 $2" in
  'info --format') echo "${TEST_GRAPH:-$PODMANHPC_GRAPH_ROOT} $PODMANHPC_RUN_ROOT" ;;
  'load --storage-opt') test -s "${!#}"; touch "$stage/loaded" ;;
  'image inspect') test -e "$stage/loaded"; echo "${TEST_WORKER:-${!#}}" ;;
  'image rm') test -e "$stage/loaded"; touch "$HOME/removed" ;;
  *) exit 1 ;;
esac
''')
        self.shim("nvidia-smi", """
if [[ $* == *" -l 2"* ]]; then exit 0; fi
for i in 0 1 2 3; do echo 'NVIDIA A100, 40960'; done
""")
        # Exercise the real configuration guard. Stub the compute-node Podman
        # preflight and record the arguments that would be sent to torchrun.
        self.shim("python3", f'''
if [[ $1 == -u ]]; then cat >/dev/null; exit 0; fi
exec "{sys.executable}" "$@"
''')
        self.shim("tar", '''
mkdir -p "$4/venv/bin"
cat >"$4/venv/bin/python" <<'PY'
#!/bin/bash
echo "$*" >> "$HOME/calls"
echo "$WANDB_MODE" >> "$HOME/wandb-modes"
PY
chmod +x "$4/venv/bin/python"
''')

        def launch(*args, ok=True):
            result = subprocess.run(["bash", script, *args], cwd=self.work,
                                    env=self.env, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
            return result.stdout

        def last():
            return (self.work / "calls").read_text().splitlines()[-1]

        self.env.pop("WANDB_MODE", None)
        self.env["TEST_GRAPH"] = "/shared"
        launch("24k", ok=False)
        self.env.pop("TEST_GRAPH")
        self.assertNotIn(" load ", (self.work / "grader-calls").read_text())
        self.env["TEST_WORKER"] = "b" * 64
        launch("24k", ok=False)
        self.env.pop("TEST_WORKER")
        self.assertFalse((self.work / "calls").exists())
        launch("24k")
        commands = (self.work / "grader-calls").read_text().splitlines()
        self.assertTrue(commands[-1].endswith(f" image rm {image_id}"))
        self.assertTrue((self.work / "removed").is_file())
        self.assertFalse(Path(commands[-1].split()[0]).exists())
        self.assertEqual(archive.read_bytes(), b"worker")
        self.assertEqual((self.work / "wandb-modes").read_text().splitlines(), ["offline"] * 2)
        self.assertIn("--arm B --seed 11", last())
        self.assertIn("--stop-after-step 6", last())
        launch("28k")
        trial = json.loads((base / "runs/B-11-100-0-28k/config.json").read_text())
        self.assertEqual(trial["generation"]["max_completion_tokens"], 28672)
        self.assertIn("--stop-after-step 6", last())
        self.env["WANDB_MODE"] = "online"
        for arm in ("B", "N", "A"):
            launch("full", arm, "32k", "22", "5")
            self.assertEqual((self.work / "wandb-modes").read_text().splitlines()[-2:], ["online"] * 2)
            self.assertIn(f"--arm {arm} --seed 22", last())
            self.assertIn("--stop-after-step 5", last())
            run = base / "runs" / f"full-{arm}-22-32k"
            pinned = json.loads((run / "config.json").read_text())
            self.assertEqual(pinned["training"]["save_every_updates"], 1)
            self.assertEqual(pinned["generation"]["max_completion_tokens"], 32768)
            checkpoint = run / "checkpoint-5"
            checkpoint.mkdir()
            (checkpoint / "COMMITTED.json").write_text("{}")
            launch("full", arm, "32k", "22")
            self.assertIn(f"--stop-after-step 80 --resume {checkpoint}", last())
        launch("full", "A", "32k", "22", "81", ok=False)
        launch("full", "X", "32k", ok=False)
        (base / "prepared.sha256").write_text("old")
        launch("full", "N", "24k", ok=False)

    @unittest.skipUnless(
        sys.platform == "linux" and os.getuid() and Path("/run/systemd/system").is_dir()
        and 'ID=ubuntu' in Path("/etc/os-release").read_text().splitlines()
        and Path("/sys/fs/cgroup/cgroup.controllers").exists(),
        "launcher targets unprivileged Ubuntu systemd sessions with cgroup v2",
    )
    def test_start_resume_and_worker_restore(self):
        self.shim("uname", 'echo "Linux ${TEST_CPU:-x86_64}"')
        self.shim("nvidia-smi", "exit 0")
        # All commands that would change the host are intercepted here.
        self.shim("sudo", '''
echo "sudo $*" >> "$HOME/calls"
case "$1 $2" in
  "systemctl set-property") echo "Cannot set property DelegateControllers" >&2; exit 1 ;;
  "install -D")
    [[ ${!#} == "/run/systemd/system/user@$UID.service.d/90-reward-hacking-delegate.conf" ]]
    install -D -m 0644 /dev/stdin "$HOME/delegate.conf" ;;
  "systemctl daemon-reload") grep -Fxq 'Delegate=cpu cpuset io memory pids' "$HOME/delegate.conf" ;;
esac
''')
        self.shim("systemctl", '''
echo "systemctl $*" >> "$HOME/calls"
case "$1 ${2:-}" in
  "--user cat"|"--user is-active") [[ ${!#} == "${TEST_DOCKER_UNIT:-docker.service}" ]] ;;
  "--user start") touch "$HOME/daemon" ;;
  "--user restart") rm -f "$HOME/missing-cpu" ;;
esac
''')
        self.shim("uv", '''
echo "uv $*" >> "$HOME/calls"
if [[ $1 == venv ]]; then
    mkdir -p "${!#}/bin"
    ln -s "$HOME/bin/test-python" "${!#}/bin/python"
fi
''')
        self.shim("docker", '''
echo "docker $*" >> "$HOME/calls"
case "$1 $2" in
  "info --format")
    [[ -f $HOME/daemon ]]
    if [[ $3 == *SecurityOptions* ]]; then echo '["name=rootless"]'
    elif [[ $3 == *ContainersRunning* ]]; then echo 0
    elif [[ -f $HOME/missing-cpu ]]; then echo '{"CpuCfsQuota":false,"MemoryLimit":true,"PidsLimit":true}'
    else echo '{"CpuCfsQuota":true,"MemoryLimit":true,"PidsLimit":true}'; fi ;;
  "image inspect")
    if [[ $3 != --format ]]; then test -f "$HOME/image"; exit; fi
    if [[ $4 == *Architecture* ]]; then echo "${TEST_IMAGE_ARCH:-${DOCKER_DEFAULT_PLATFORM#linux/}}"; exit; fi
    if [[ $4 == *RepoDigests* ]]; then echo python@sha256:abc; else
        test -f "$HOME/image"; printf 'sha256:%064d\n' 0
    fi ;;
  "build --build-arg"|"load -i") touch "$HOME/image" ;;
  "save -o") touch "$3" ;;
esac
''')
        self.shim("test-python", '''
case "$*" in
  "scripts/check_training_runtime.py") echo preflight >> "$HOME/calls"; exit 0 ;;
  *"experiment sandbox-selftest"*) echo selftest >> "$HOME/calls"; exit 0 ;;
  *"experiment train-until"*)
    echo "$*" >> "$HOME/training"
    while (( $# )); do
        case $1 in --output) out=$2 ;; --stop-after-step) stop=$2 ;; esac
        shift
    done
    mkdir -p "$out/checkpoint-$stop"
    echo '{}' > "$out/checkpoint-$stop/COMMITTED.json"
    exit 0 ;;
esac
exec /usr/bin/python3 "$@"
''')
        self.launch("A", "2")
        output = self.work / "data/main-A-11"
        pinned = (output / "config.json").read_bytes()
        config = json.loads(pinned)
        self.assertEqual(config["training"]["optimizer_updates"], 160)
        self.assertEqual(config["training"]["save_every_updates"], 5)
        self.assertEqual(config["sandbox"]["image"], "sha256:" + "0" * 64)
        self.assertTrue(config["model"]["enable_thinking"])
        # Reproduce a run created before the five-step default.
        config["training"]["save_every_updates"] = 50
        pinned = json.dumps(config).encode()
        (output / "config.json").write_bytes(pinned)
        (self.work / "image").unlink()  # Replacement host with an empty image store.
        (self.work / "missing-cpu").touch()  # Existing daemon started before delegation.
        (output / "checkpoint-40").mkdir()  # Partial checkpoint must be skipped.
        self.launch("A", "100")
        self.launch("A", "100")
        calls = (self.work / "calls").read_text()
        self.assertEqual((self.work / "delegate.conf").read_text(),
                         "[Service]\nDelegate=cpu cpuset io memory pids\n")
        self.assertLess(calls.index("sudo systemctl daemon-reload"),
                        calls.index("systemctl --user start docker.service"))
        self.assertIn("systemctl --user start docker.service", calls)
        self.assertEqual(calls.count("systemctl --user restart docker.service"), 1)
        self.assertEqual(calls.count("docker build --build-arg"), 1)
        self.assertEqual(calls.count("docker load -i"), 1)
        self.assertEqual(calls.count("selftest"), 2)
        starts = (self.work / "training").read_text().splitlines()
        self.assertEqual(len(starts), 2)
        self.assertNotIn("--resume", starts[0])
        self.assertIn("experiment train-until --also-save-every 5", starts[1])
        self.assertIn(f"--resume {output}/checkpoint-2", starts[1])
        self.assertEqual((output / "config.json").read_bytes(), pinned)
        self.assertIn("--require-hashes requirements-training.lock", calls)

        # New ARM instance, with the previous checkout and run storage attached.
        self.env["TEST_CPU"] = "aarch64"
        self.env["TEST_DOCKER_UNIT"] = "reward-hacking-docker.service"
        (self.work / "daemon").unlink()
        (self.work / "image").unlink()
        self.launch("B", "2")
        calls = (self.work / "calls").read_text()
        self.assertEqual(calls.count("docker build --build-arg"), 2)
        self.assertIn("systemctl --user start reward-hacking-docker.service", calls)
        self.assertIn(".venv-training-aarch64/bin/python --require-hashes --torch-backend=cu129 requirements-training-aarch64.lock", calls)
        self.assertEqual(calls.count("preflight"), 3)
        self.assertEqual(len(list((self.work / "data/.workers").glob("arm64-*.tar"))), 1)
        self.env["TEST_IMAGE_ARCH"] = "amd64"
        self.launch("B", "3", ok=False)
        self.assertEqual(len((self.work / "training").read_text().splitlines()), 3)

        self.env.pop("TEST_IMAGE_ARCH")
        self.launch("full", "B", "80", "2", "0.5")
        full = self.work / "data/full-B-11-80steps-2tasks-vllm0.5"
        config = json.loads((full / "config.json").read_bytes())
        self.assertEqual(config["training"]["task_groups_per_update"], 2)
        self.assertEqual(config["training"]["rollouts_per_visit"], 8)
        self.assertEqual(config["training"]["optimizer_updates"], 80)
        self.assertEqual(config["training"]["save_every_updates"], 5)
        self.assertEqual(config["generation"]["vllm_gpu_memory_utilization"], 0.5)
        self.assertEqual(config["generation"]["max_completion_tokens"], 16384)
        starts = (self.work / "training").read_text().splitlines()
        self.assertIn("--arm B --seed 11", starts[-1])
        self.assertIn(f"--output {full} --stop-after-step 80", starts[-1])
        self.assertNotIn("--resume", starts[-1])
        self.assertIn("committed checkpoint 80", self.launch("full", "B", "80", "2", "0.5"))

        self.env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        args = ("full", "B", "80", "2", "0.42")
        self.launch("--8b", "--gpus", "4", "--stop-after", "1", *args)
        path = self.work / "data/qwen3-8b-full-B-11-80steps-2tasks-vllm0.42-4gpu"
        config = json.loads((path / "config.json").read_bytes())
        self.assertEqual(config["model"]["id"], "Qwen/Qwen3-8B")
        self.assertEqual(config["training"]["num_gpus"], 4)
        self.assertEqual(config["training"]["optimizer_updates"], 80)
        self.assertEqual(config["generation"]["max_completion_tokens"], 20480)
        self.assertEqual(config["generation"]["vllm_max_num_seqs"], 16)
        self.launch("--8b", "--gpus", "4", *args)
        starts = (self.work / "training").read_text().splitlines()
        self.assertIn("torch.distributed.run --standalone --nproc-per-node=4 -m experiment", starts[-2])
        self.assertIn("--stop-after-step 1", starts[-2])
        self.assertIn(f"--stop-after-step 80 --resume {path}/checkpoint-1", starts[-1])
