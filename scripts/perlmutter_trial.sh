#!/bin/bash
# Run "bash scripts/perlmutter_trial.sh prepare" on a login node first.
# salloc -A "$ACCOUNT" -N1 -q interactive -C 'gpu&hbm40g' -G4 -t 01:30:00
# Inside an interactive allocation, from the repository root, run
# srun -N1 -n1 --gpus=4 --cpu-bind=none bash scripts/perlmutter_trial.sh
# Append 20k, 24k, 28k or 32k for a six-step trial.
# Append full ARM CAP [SEED] [STOP] to start or resume an 80-update run.
set -eo pipefail
umask 077
module load cray-python/3.12.12
set -u
cd "$(dirname "$0")/.."
base=${RH_BASE:-"$SCRATCH/reward-hacking-pm"}
export HF_HOME="$base/hf" PYTHONPATH="$PWD/src:$PWD" PYTHONNOUSERSITE=1
export WANDB_MODE="${WANDB_MODE:-offline}" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_ENABLE_V1_MULTIPROCESSING=0 TRAINING_GPUS=4
export HF_HUB_DISABLE_XET=1
export RH_BASE="$base"
mode=${1:-20k}

prepare() {
    mkdir -p "$base"
    stage=$(mktemp -d /tmp/rh-prep.XXXXXXXX)
    trap 'rm -rf -- "${stage:?}"' EXIT
    export UV_CACHE_DIR="$stage/cache" UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=2
    if [[ ! -f $base/venv.tar ]]; then
        python3 -m pip install --target "$stage/tools" --no-cache-dir uv==0.13.9
        uv="$stage/tools/bin/uv"
        "$uv" venv --relocatable --no-managed-python --python "$(command -v python3)" "$stage/venv"
        "$uv" pip sync --python "$stage/venv/bin/python" --no-build --require-hashes requirements-training.lock
        "$uv" pip check --python "$stage/venv/bin/python"
        tar -cf "$base/venv.tar.partial" -C "$stage" venv
        mv "$base/venv.tar.partial" "$base/venv.tar"
    else
        tar -xf "$base/venv.tar" -C "$stage"
    fi
    py="$stage/venv/bin/python"
    worker=localhost/rh-grader:$(sha256sum sandbox/worker.py | cut -c1-12)
    if ! podman-hpc image exists "$worker"; then
        image=docker.io/library/python@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
        podman-hpc pull "$image"
        podman-hpc build --network=none --pull=never --build-arg PYTHON_IMAGE="$image" -t "$worker" sandbox
        podman-hpc migrate "$worker"
    fi
    id=$(podman-hpc image inspect --format '{{.Id}}' "$worker")
    [[ $id =~ ^[0-9a-f]{64}$ ]] || { echo "Invalid worker image ID" >&2; exit 1; }
    # Keep the migrated image for standalone use. Training loads the original
    # OCI layers once, avoiding a squashfuse_ll daemon for every test case.
    if [[ ! -s "$base/worker-$id.tar" ]]; then
        podman-hpc save --format oci-archive --output "$base/worker-$id.tar.partial" "$id"
        mv "$base/worker-$id.tar.partial" "$base/worker-$id.tar"
    fi
    printf 'sha256:%s\n' "$id" > "$base/worker.id"
    export HF_HUB_OFFLINE=0
}

if [[ $mode == prepare || $mode == verify ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]] || { echo "Run $mode outside an allocation"; exit 1; }
    export CUDA_VISIBLE_DEVICES=""
    if [[ $mode == prepare ]]; then
        prepare
    else
        py=${2:?pass the prepared Python executable}
    fi
    "$py" - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from experiment.checkpoints import implementation_hash
from experiment.config import read_config, validate_config
from experiment.journal import atomic_write
from experiment.prompt_cache import prepare_prompt_cache
from experiment.sandbox import DockerSandbox
from experiment.training import check_training_packages
base = Path(os.environ["RH_BASE"])
check_training_packages(use_vllm=True, use_wandb=True)
c = read_config("configs/qwen8b.yaml")
c["training"].update(task_groups_per_update=2, optimizer_updates=80, num_gpus=4)
c["generation"].update(vllm_gpu_memory_utilization=0.42, vllm_max_num_seqs=16)
c["sandbox"].update(profile="perlmutter", image=(base / "worker.id").read_text().strip())
model = c["model"]
path = snapshot_download(model["id"], revision=model["revision"], max_workers=2,
                         local_files_only=os.environ["HF_HUB_OFFLINE"] == "1")
tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", trust_remote_code=False)
print("Maximum prompt length", prepare_prompt_cache(c, tokenizer)["payload"]["max_prompt_tokens"])
print("Grader", DockerSandbox(**c["sandbox"]).preflight())
for size in (20, 24, 28, 32):
    filename = "trial.json" if size == 20 else f"trial-{size}k.json"
    c["generation"]["max_completion_tokens"] = size * 1024
    validate_config(c, resolved=True)
    atomic_write(base / filename, json.dumps(c, indent=2).encode())
atomic_write(base / "prepared.sha256", implementation_hash().encode())
PY
    exit
fi

die() { echo "$*" >&2; exit 1; }
if [[ $mode == full ]]; then
    (( $# >= 3 && $# <= 5 )) || die "Use full ARM 20k|24k|28k|32k [SEED] [STOP]"
    arm=$2
    cap=$3
    seed=${4:-11}
    stop=${5:-80}
    [[ $arm =~ ^(B|N|A)$ ]] || die "Choose B, N or A."
    [[ $seed =~ ^(11|22|33)$ ]] || die "Choose seed 11, 22 or 33."
    [[ $stop =~ ^[1-9][0-9]?$ ]] && (( stop <= 80 )) || die "Choose a stop step from 1 to 80."
else
    (( $# <= 1 )) || die "Use a token cap alone for the six-step trial."
    arm=B seed=11 stop=6 cap=$mode
fi
case $cap in
    20k) config="$base/trial.json" ;;
    24k|28k|32k) config="$base/trial-$cap.json" ;;
    *) die "Use 20k, 24k, 28k or 32k." ;;
esac
: "${SLURM_JOB_ID:?use salloc or sbatch after CPU setup}"
[[ -s "$base/venv.tar" && -s "$config" && -s "$base/prepared.sha256" ]] ||
    die "Run prepare on the login node first."
if [[ $mode == full ]]; then
    run="$base/runs/full-$arm-$seed-$cap"
else
    run="$base/runs/B-11-${SLURM_JOB_ID}-${SLURM_STEP_ID:-0}"
    if [[ $cap != 20k ]]; then run="$run-$cap"; fi
fi
mkdir -p "$run"
exec 9>"$run/launcher.lock"
flock -n 9 || die "Another launcher owns $run."
python3 - "$config" "$run/config.json" "$mode" "$cap" <<'PY'
import json, sys
from pathlib import Path
from experiment.checkpoints import implementation_hash
from experiment.config import validate_config
from experiment.journal import atomic_write

source, dest = map(Path, sys.argv[1:3])
if (source.parent / "prepared.sha256").read_text() != implementation_hash():
    raise SystemExit("Code changed after preparation. Run prepare again before allocating GPUs.")
config = json.loads(source.read_bytes())
training = config["training"]
if sys.argv[3] == "full":
    # Historical forecasts need the exact generating policy for every update.
    training["save_every_updates"] = 1
validate_config(config, resolved=True)
if (training["optimizer_updates"], training["task_groups_per_update"],
    training["rollouts_per_visit"], training["num_gpus"],
    config["generation"]["max_completion_tokens"]) != (80, 2, 8, 4, int(sys.argv[4][:-1]) * 1024):
    raise SystemExit("Prepared schedule or completion limit differs from the requested study.")
if dest.exists():
    if json.loads(dest.read_bytes()) != config:
        raise SystemExit("Run configuration changed. Use the original settings or a fresh RH_BASE.")
else:
    atomic_write(dest, json.dumps(config, indent=2).encode())
PY
latest=-1
for marker in "$run"/checkpoint-*/COMMITTED.json; do
    [[ -f $marker ]] || continue
    dir=${marker%/*}
    step=${dir##*checkpoint-}
    if [[ $step =~ ^(0|[1-9][0-9]*)$ ]] && (( step > latest )); then latest=$step; fi
done
resume=()
if (( latest >= stop )); then
    echo "$run already has committed checkpoint $latest"
    exit 0
elif (( latest >= 0 )); then
    resume=(--resume "$run/checkpoint-$latest")
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits |
    awk -F, '{print; if ($1 !~ /A100/ || $2+0 < 39000) wrong=1}
             END {exit (wrong || NR != 4)}' || die "Requires four A100s with at least 40 GB each."
exec > >(tee -a "$run/console.log") 2>&1
echo "Perlmutter arm $arm seed $seed to step $stop on $(hostname) at $(date -u). Run $run"
stage=$(mktemp -d /tmp/rh-training.XXXXXXXX)
export XDG_CACHE_HOME="$stage/cache" TRITON_CACHE_DIR="$stage/triton"
export TORCHINDUCTOR_CACHE_DIR="$stage/inductor" VLLM_CACHE_ROOT="$stage/vllm"
export WANDB_CACHE_DIR="$stage/wandb-cache" WANDB_DATA_DIR="$stage/wandb-data"
nvidia-smi --query-gpu=timestamp,index,name,memory.total,memory.used,utilization.gpu --format=csv -l 2 >> "$run/gpus.csv" &
monitor=$!
cleanup() {
    kill "$monitor" 2>/dev/null || true
    if [[ -n ${loaded_worker:-} ]]; then
        podman-hpc image rm "$loaded_worker" || echo "Could not remove staged grader image" >&2
    fi
    rm -rf --one-file-system -- "${stage:?}"
}
loaded_worker=
trap cleanup EXIT
# All ranks share one immutable image, but no containers or writable layers.
# Do not use the shared squash store, even if it contains the same image ID.
worker_id=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sandbox"]["image"].removeprefix("sha256:"))' "$run/config.json")
[[ $worker_id =~ ^[0-9a-f]{64}$ && -s "$base/worker-$worker_id.tar" ]] ||
    die "Missing pinned grader archive. Repeat prepare on the login node."
export PODMANHPC_GRAPH_ROOT="$stage/graph" PODMANHPC_RUN_ROOT="$stage/run"
export PODMANHPC_CONFIG_HOME="$stage/config" SQUASH_DIR="$stage/empty-store"
overlay=$(command -v fuse-overlayfs) || die "Missing fuse-overlayfs for the local grader."
export PODMANHPC_MOUNT_PROGRAM="$overlay"
[[ $(podman-hpc info --format '{{.Store.GraphRoot}} {{.Store.RunRoot}}') == "$stage/graph $stage/run" ]] ||
    die "Podman-HPC did not select the job's private grader storage."
podman-hpc load --storage-opt ignore_chown_errors=true --input "$base/worker-$worker_id.tar"
[[ $(podman-hpc image inspect --format '{{.Id}}' "$worker_id") == "$worker_id" ]] ||
    die "Staged grader image differs from the pinned worker."
loaded_worker=$worker_id
echo "Staged grader $worker_id in private storage at $stage/graph"
python3 -u - "$run/config.json" <<'PY'
import json, sys
from experiment.sandbox import DockerSandbox
print("Compute-node grader", DockerSandbox(**json.load(open(sys.argv[1]))["sandbox"]).preflight())
PY
echo "Unpacking prepared environment at $(date -u)"
tar -xf "$base/venv.tar" -C "$stage"
py="$stage/venv/bin/python"
"$py" -u scripts/check_training_runtime.py
"$py" -u -m torch.distributed.run --standalone --nproc-per-node=4 -m experiment train-until \
    --config "$run/config.json" --arm "$arm" --seed "$seed" --output "$run" \
    --stop-after-step "$stop" "${resume[@]}"
echo "Training exited at $(date -u). Audit on the login node with scripts/audit_training.py $run --through $stop"
