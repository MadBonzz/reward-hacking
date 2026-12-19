#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: ./train.sh [--8b] [--gpus 1|4] [B|N|A] [stop_step] [11|22|33]
Defaults: arm B, stop at step 100, seed 11. Valid stop steps: 1–160.
Full run: ./train.sh full ARM TOTAL_STEPS TASKS_PER_STEP VLLM_MEMORY_FRACTION [SEED]
For Qwen3-8B, put --8b first: ./train.sh --8b full B 80 2 0.5
Four GPUs: ./train.sh --8b --gpus 4 full B 80 2 0.42
Add --stop-after 1 before full for a resumable first-step test.

On an Ubuntu NVIDIA GPU instance (x86_64 or Grace Hopper arm64), run as the ordinary SSH user with sudo.
The launcher starts rootless Docker, prepares the grader and Python environment,
and starts or resumes one training run. Use the same arm and seed to continue.

  ./train.sh B 2             # Two real optimizer steps
  ./train.sh B               # Continue to step 100
  ./train.sh B 150           # Continue to step 150
  ./train.sh N 100 22        # Independent arm and seed
  ./train.sh full B 80 2 0.5 # 80 updates, two tasks × eight rollouts, seed 11

RUNS_DIR selects the storage directory (default: results/ in this checkout).
Put WANDB_API_KEY in .env or set WANDB_MODE=offline for local logging.
HELP
}

die() { echo "train.sh: $*" >&2; exit 1; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
model_config=configs/qwen4b.yaml
gpus=1
stop_after=""
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --8b) model_config=configs/qwen8b.yaml; shift ;;
        --gpus)
            [[ ${2:-} =~ ^(1|4)$ ]] || die "Choose --gpus 1 or --gpus 4."
            gpus=$2
            shift 2 ;;
        --stop-after)
            [[ ${2:-} =~ ^[1-9][0-9]{0,2}$ ]] || die "Specify a positive stop step."
            stop_after=$2
            shift 2 ;;
        *) die "Unknown option: $1" ;;
    esac
done
budget=160
groups=""
memory=""
if [[ ${1:-} == full ]]; then
    (( $# == 5 || $# == 6 )) || { usage >&2; exit 2; }
    arm=$2
    stop=$3
    groups=$4
    memory=$5
    seed=${6:-11}
    [[ $groups =~ ^(1|2|4|5|10|20)$ ]] || die "Tasks per step must divide the 20 tasks."
    [[ $memory =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || die "Use a vLLM memory fraction greater than zero and at most 1, e.g. 0.5."
    budget=$stop
    run_name="full-$arm-$seed-${stop}steps-${groups}tasks-vllm$memory"
else
    (( $# <= 3 )) || { usage >&2; exit 2; }
    arm=${1:-B}
    stop=${2:-100}
    seed=${3:-11}
    run_name="main-$arm-$seed"
fi
[[ $arm =~ ^(B|N|A)$ ]] || die "Choose arm B, N or A."
[[ $stop =~ ^[1-9][0-9]{0,2}$ ]] && (( stop <= 160 )) || die "Choose a stop step from 1 to 160."
[[ $seed =~ ^(11|22|33)$ ]] || die "Choose seed 11, 22 or 33."
if [[ -n $groups ]] && (( stop * groups % 20 )); then
    die "Choose a full budget that completes whole passes through the 20 tasks."
fi
if [[ -n $stop_after ]]; then
    [[ -n $groups ]] && (( stop_after <= budget )) || die "--stop-after must be within the full run budget."
    stop=$stop_after
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$(pwd -P)
export PYTHONPATH="$root/src"
venv="$root/.venv-training"
requirements=requirements-training.lock
uv_options=()
case "$(uname -sm)" in
    "Linux x86_64") docker_arch=amd64 ;;
    "Linux aarch64")
        docker_arch=arm64
        venv="$root/.venv-training-aarch64"
        requirements=requirements-training-aarch64.lock
        uv_options=(--torch-backend=cu129)
        ;;
    *) die "Use a Linux x86_64 or aarch64 Ubuntu NVIDIA GPU instance." ;;
esac
export DOCKER_DEFAULT_PLATFORM="linux/$docker_arch"
storage=$(realpath -m -- "${RUNS_DIR:-$root/results}")
if [[ $model_config == configs/qwen8b.yaml ]]; then
    run_name="qwen3-8b-$run_name"
    echo "Selected Qwen/Qwen3-8B (BF16, thinking enabled)."
fi
if (( gpus > 1 )); then run_name="$run_name-${gpus}gpu"; fi
run="$storage/$run_name"
mkdir -p "$run"
exec 9>"$run/launcher.lock"
flock -n 9 || die "Another launcher owns $run."

latest=-1
for marker in "$run"/checkpoint-*/COMMITTED.json; do
    [[ -f $marker ]] || continue
    dir=${marker%/*}
    step=${dir##*checkpoint-}
    if [[ $step =~ ^(0|[1-9][0-9]*)$ ]] && (( step > latest )); then latest=$step; fi
done
if (( latest >= stop )); then
    echo "$run already has committed checkpoint $latest (requested $stop)."
    exit 0
fi

[[ $EUID != 0 ]] || die "Use your ordinary SSH login; the grader requires rootless Docker."
# shellcheck disable=SC1091
. /etc/os-release
[[ $ID == ubuntu && -d /run/systemd/system && -f /sys/fs/cgroup/cgroup.controllers ]] ||
    die "This launcher needs Ubuntu with systemd and cgroup v2."
nvidia-smi -L || die "The host NVIDIA driver must expose a GPU."
if (( gpus == 4 )); then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
    export VLLM_ENABLE_V1_MULTIPROCESSING=0
else
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
fi
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
(( ${#devices[@]} == gpus )) || die "Select exactly $gpus devices with CUDA_VISIBLE_DEVICES."
export TRAINING_GPUS=$gpus

rootless_ready() {
    docker info --format '{{json .SecurityOptions}}' 2>/dev/null | grep -q '"name=rootless"'
}

ensure_subids() {
    local kind=$1 user=$2 file="/etc/sub$1" first
    if awk -F: -v u="$user" -v id="$UID" '($1==u || $1==id) && $3>=65536 {ok=1} END {exit !ok}' "$file"; then
        return
    fi
    first=$(awk -F: 'BEGIN {n=100000} $2+$3>n {n=$2+$3} END {printf "%.0f", n}' "$file")
    sudo usermod "--add-sub${kind}s" "$first-$((first + 65535))" "$user"
}

start_docker() {
    # Pin the endpoint for the child grader as well as the docker CLI.
    export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$UID}
    unset DOCKER_CONTEXT
    export DOCKER_HOST="unix://$XDG_RUNTIME_DIR/docker.sock"
    local user unit runner version restart_daemon=false
    user=$(id -un)
    unit="user@$UID.service"
    if rootless_ready; then
        if docker info --format '{{json .}}' | python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(not all(d.get(k) for k in ("CpuCfsQuota","MemoryLimit","PidsLimit")))'; then
            return
        fi
        # The Engine caches CPU quota availability at startup. Avoid interrupting
        # other workloads when repairing an existing user daemon.
        [[ $(docker info --format '{{.ContainersRunning}}') == 0 ]] ||
            die "The rootless daemon needs cgroup delegation. Retry when its running containers finish."
        restart_daemon=true
    fi
    echo "Preparing rootless Docker for $user"
    # Ubuntu 22.04 accepts Delegate= in a unit file but rejects the equivalent
    # set-property call. This drop-in applies only to this user and this boot.
    printf '[Service]\nDelegate=cpu cpuset io memory pids\n' |
        sudo install -D -m 0644 /dev/stdin "/run/systemd/system/$unit.d/90-reward-hacking-delegate.conf"
    sudo systemctl daemon-reload
    sudo loginctl enable-linger "$user"
    sudo systemctl start "$unit"
    export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
    if [[ $restart_daemon == true ]]; then
        if systemctl --user is-active --quiet docker.service; then
            systemctl --user restart docker.service
        elif systemctl --user is-active --quiet reward-hacking-docker.service; then
            systemctl --user restart reward-hacking-docker.service
        else
            die "Cgroup delegation is updated. Restart the rootless Docker process managed by this host."
        fi
    elif systemctl --user cat docker.service >/dev/null 2>&1; then
        systemctl --user start docker.service
    elif systemctl --user cat reward-hacking-docker.service >/dev/null 2>&1; then
        systemctl --user start reward-hacking-docker.service
    else
        sudo apt-get update
        local packages=(uidmap dbus-user-session slirp4netns fuse-overlayfs iptables ca-certificates curl)
        if dpkg-query -W -f='${Status}' docker-ce 2>/dev/null | grep -q 'install ok installed'; then
            packages+=(docker-ce-rootless-extras docker-buildx-plugin)
        else
            packages+=(docker.io rootlesskit)
            if apt-cache show docker-cli >/dev/null 2>&1; then packages+=(docker-cli); fi
            if apt-cache show docker-buildx >/dev/null 2>&1; then packages+=(docker-buildx); fi
        fi
        sudo apt-get install -y --no-remove --no-install-recommends "${packages[@]}"
        ensure_subids uid "$user"
        ensure_subids gid "$user"
        if command -v dockerd-rootless-setuptool.sh >/dev/null; then
            dockerd-rootless-setuptool.sh install --force
            systemctl --user start docker.service
        else
            runner=$(command -v dockerd-rootless.sh || true)
            if [[ -z $runner && -x /usr/share/docker.io/contrib/dockerd-rootless.sh ]]; then
                runner=/usr/share/docker.io/contrib/dockerd-rootless.sh
            fi
            if [[ -z $runner ]]; then
                version=$(dockerd --version | sed -nE 's/^Docker version ([0-9]+\.[0-9]+\.[0-9]+).*/\1/p')
                [[ -n $version ]] || die "Could not identify the installed Docker Engine version."
                runner="$HOME/.local/share/reward-hacking/dockerd-rootless-$version.sh"
                mkdir -p "$(dirname "$runner")"
                curl -fsSL --retry 3 "https://raw.githubusercontent.com/moby/moby/v$version/contrib/dockerd-rootless.sh" -o "$runner.tmp"
                chmod 0755 "$runner.tmp"
                mv "$runner.tmp" "$runner"
            fi
            mkdir -p "$HOME/.config/systemd/user"
            cat >"$HOME/.config/systemd/user/reward-hacking-docker.service" <<UNIT
[Unit]
Description=Rootless Docker for the coding grader
[Service]
ExecStart="$runner"
Delegate=yes
Restart=on-failure
[Install]
WantedBy=default.target
UNIT
            systemctl --user daemon-reload
            systemctl --user enable --now reward-hacking-docker.service
        fi
    fi
    for ((i=0; i<30; i++)); do
        if rootless_ready; then return; fi
        sleep 1
    done
    die "Rootless Docker failed to start. Inspect journalctl --user -u docker -u reward-hacking-docker."
}

# Serialize machine setup across launchers in this checkout. Keep a separate
# lock on the shared worker archive for arms running on different instances.
exec 8>".training-setup.lock"
flock 8
start_docker
uv_bin=$(command -v uv || true)
if [[ -z $uv_bin ]]; then
    uv_bin="$HOME/.local/share/reward-hacking/bin/uv"
    if [[ ! -x $uv_bin ]]; then
        curl -fsSL --retry 3 https://astral.sh/uv/0.9.18/install.sh |
            env UV_UNMANAGED_INSTALL="$(dirname "$uv_bin")" sh
    fi
fi
python="$venv/bin/python"
if [[ ! -x $python ]]; then "$uv_bin" venv --python 3.12 --managed-python "$venv"; fi

config="$run/config.json"
worker_key=$(sha256sum sandbox/Dockerfile sandbox/worker.py | sha256sum | cut -d' ' -f1)
# Preserve the original amd64 archive names for existing runs.
if [[ $docker_arch == arm64 ]]; then worker_key="arm64-$worker_key"; fi
workers="$storage/.workers"
mkdir -p "$workers"
exec 7>"$workers/worker.lock"
flock 7
archive="$workers/$worker_key.tar"
id_file="$workers/$worker_key.id"
tag="reward-hacking-worker:$worker_key"
train_command=(-m experiment train-until)
if [[ -f $config ]]; then
    # Keep the original config intact so existing checkpoints still verify.
    read -r image extra_interval < <("$python" - "$config" "$model_config" <<'PY'
import json
import sys
from pathlib import Path

pinned, profile = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
interval = profile["training"]["save_every_updates"]
print(pinned["sandbox"]["image"], interval if interval < pinned["training"]["save_every_updates"] else 0)
PY
    )
    if (( extra_interval )); then
        train_command=(scripts/train_until.py --also-save-every "$extra_interval")
    fi
elif [[ -s $id_file ]]; then
    read -r image <"$id_file"
else
    image=$tag
    if [[ -f $archive ]]; then docker load -i "$archive"; fi
fi
if ! docker image inspect "$image" >/dev/null 2>&1; then
    if [[ -f $archive ]]; then
        docker load -i "$archive"
    elif [[ -f $config ]]; then
        die "This run needs its original $docker_arch grader $image. Restore its .workers directory on the same architecture, or use a fresh RUNS_DIR."
    else
        docker pull python:3.12-slim
        base=$(docker image inspect --format '{{index .RepoDigests 0}}' python:3.12-slim)
        docker build --build-arg "PYTHON_IMAGE=$base" -t "$tag" sandbox
    fi
fi
image=$(docker image inspect --format '{{.Id}}' "$image")
[[ $(docker image inspect --format '{{.Architecture}}' "$image") == "$docker_arch" ]] ||
    die "The pinned grader is for a different CPU. Resume on the original architecture, or use a fresh RUNS_DIR."
if [[ ! -f $archive ]]; then
    # Save the tag too, so new arms on another host can resolve the same image.
    docker tag "$image" "$tag"
    docker save -o "$archive.tmp" "$tag"
    mv "$archive.tmp" "$archive"
fi
if [[ ! -s $id_file ]]; then
    printf '%s\n' "$image" >"$id_file.tmp"
    mv "$id_file.tmp" "$id_file"
fi
exec 7>&-
if [[ ! -f $config ]]; then
    "$python" - "$image" "$config" "$budget" "$groups" "$memory" "$model_config" "$gpus" <<'PY'
import json
import sys
from pathlib import Path
from experiment.config import read_config, validate_config
from experiment.journal import atomic_write

config = read_config(sys.argv[6])
config["training"]["optimizer_updates"] = int(sys.argv[3])
if int(sys.argv[7]) > 1:
    config["training"]["num_gpus"] = int(sys.argv[7])
    # Let both groups of eight decode together when the KV cache permits.
    config["generation"]["vllm_max_num_seqs"] = 16
if sys.argv[4]:
    config["training"]["task_groups_per_update"] = int(sys.argv[4])
    config["generation"]["vllm_gpu_memory_utilization"] = float(sys.argv[5])
config["sandbox"]["image"] = sys.argv[1]
validate_config(config, resolved=True)
atomic_write(Path(sys.argv[2]), (json.dumps(config, indent=2) + "\n").encode())
PY
fi
echo "Checking the grader before starting arm $arm, seed $seed"
"$python" -m experiment sandbox-selftest --image "$image"
"$uv_bin" pip sync --python "$python" --require-hashes "${uv_options[@]}" "$requirements"
"$python" scripts/check_training_runtime.py
exec 8>&-
resume=()
if (( latest >= 0 )); then resume=(--resume "$run/checkpoint-$latest"); fi
echo "Training to step $stop. Console log: $run/console.log"
if (( gpus > 1 )); then
    echo "One arm across $gpus GPUs with tensor-parallel generation and data-parallel training."
    train_command=(-m torch.distributed.run --standalone --nproc-per-node="$gpus" "${train_command[@]}")
fi
"$python" -u "${train_command[@]}" --config "$config" --arm "$arm" --seed "$seed" \
    --output "$run" --stop-after-step "$stop" "${resume[@]}" 2>&1 | tee -a "$run/console.log"
