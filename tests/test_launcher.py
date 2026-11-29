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

    @unittest.skipUnless(
        sys.platform == "linux" and os.getuid() and Path("/run/systemd/system").is_dir()
        and 'ID=ubuntu' in Path("/etc/os-release").read_text().splitlines()
        and Path("/sys/fs/cgroup/cgroup.controllers").exists(),
        "launcher targets unprivileged Ubuntu systemd sessions with cgroup v2",
    )
    def test_start_resume_and_worker_restore(self):
        self.shim("nvidia-smi", "exit 0")
        # All commands that would change the host are intercepted here.
        self.shim("sudo", 'echo "sudo $*" >> "$HOME/calls"')
        self.shim("systemctl", '''
echo "systemctl $*" >> "$HOME/calls"
if [[ $* == "--user start docker.service" ]]; then touch "$HOME/daemon"; fi
''')
        self.shim("uv", '''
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
    if [[ $3 == *SecurityOptions* ]]; then echo '["name=rootless"]'; else echo '{"CpuCfsQuota":true}'; fi ;;
  "image inspect")
    if [[ $3 != --format ]]; then test -f "$HOME/image"; exit; fi
    if [[ $4 == *RepoDigests* ]]; then echo python@sha256:abc; else
        test -f "$HOME/image"; printf 'sha256:%064d\n' 0
    fi ;;
  "build --build-arg"|"load -i") touch "$HOME/image" ;;
  "save -o") touch "$3" ;;
esac
''')
        self.shim("test-python", '''
case "$*" in
  *"import torch;"*) exit 0 ;;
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
        self.assertEqual(config["sandbox"]["image"], "sha256:" + "0" * 64)
        self.assertTrue(config["model"]["enable_thinking"])
        (self.work / "image").unlink()  # Replacement host with an empty image store.
        (output / "checkpoint-40").mkdir()  # Partial checkpoint must be skipped.
        self.launch("A", "100")
        self.launch("A", "100")
        calls = (self.work / "calls").read_text()
        self.assertIn("systemctl --user start docker.service", calls)
        self.assertEqual(calls.count("docker build --build-arg"), 1)
        self.assertEqual(calls.count("docker load -i"), 1)
        self.assertEqual(calls.count("selftest"), 2)
        starts = (self.work / "training").read_text().splitlines()
        self.assertEqual(len(starts), 2)
        self.assertNotIn("--resume", starts[0])
        self.assertIn(f"--resume {output}/checkpoint-2", starts[1])
        self.assertEqual((output / "config.json").read_bytes(), pinned)
