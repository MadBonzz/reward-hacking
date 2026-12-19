#!/bin/bash
# Run "bash scripts/perlmutter_trial.sh prepare" on a login node first.
# salloc -A "$ACCOUNT" -N1 -q interactive -C 'gpu&hbm40g' -G4 -t 01:30:00
# Inside an interactive allocation, from the repository root, run
# srun -N1 -n1 --gpus=4 --cpu-bind=none bash scripts/perlmutter_trial.sh
# Append 24k for a separate six-step memory trial on the same task schedule.
set -eo pipefail
umask 077
module load cray-python/3.12.12
set -u
cd "$(dirname "$0")/.."
base=${RH_BASE:-"$SCRATCH/reward-hacking-pm"}
export HF_HOME="$base/hf" PYTHONPATH="$PWD/src:$PWD" PYTHONNOUSERSITE=1
export WANDB_MODE=offline HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_ENABLE_V1_MULTIPROCESSING=0 TRAINING_GPUS=4
export HF_HUB_DISABLE_XET=1
export RH_BASE="$base"
if [[ ${1:-} == prepare ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]] || { echo "Run prepare outside an allocation"; exit 1; }
    mkdir -p "$base"
    stage=$(mktemp -d /tmp/rh-prep.XXXXXXXX)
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
    HF_HUB_OFFLINE=0 "$py" - <<'PY'
from experiment.config import read_config
from huggingface_hub import snapshot_download
m = read_config("configs/qwen8b.yaml")["model"]
snapshot_download(m["id"], revision=m["revision"], max_workers=2)
PY
    worker=localhost/rh-grader:$(sha256sum sandbox/worker.py | cut -c1-12)
    if ! podman-hpc image exists "$worker"; then
        image=docker.io/library/python@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
        podman-hpc pull "$image"
        podman-hpc build --network=none --pull=never --build-arg PYTHON_IMAGE="$image" -t "$worker" sandbox
        podman-hpc migrate "$worker"
    fi
    podman-hpc image inspect --format 'sha256:{{.Id}}' "$worker" > "$base/worker.id"
    bash scripts/perlmutter_trial.sh verify "$stage/venv/bin/python"
    exit
fi

if [[ ${1:-} == verify ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]] || exit 1
    export CUDA_VISIBLE_DEVICES=""
    py=$2
    "$py" - <<'PY'
import json, os
from pathlib import Path
from importlib.metadata import version
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from experiment.config import read_config, validate_config
from experiment.journal import atomic_write
from experiment.prompt_cache import prepare_prompt_cache
from experiment.sandbox import DockerSandbox
from experiment.training import PINNED
base = Path(os.environ["RH_BASE"])
for pkg, expected in {**PINNED, "vllm": "0.10.2", "wandb": "0.31.2"}.items():
    if version(pkg).split("+")[0] != expected:
        raise RuntimeError(f"Unexpected {pkg} version")
c = read_config("configs/qwen8b.yaml")
c["training"].update(task_groups_per_update=2, optimizer_updates=80, num_gpus=4)
c["generation"].update(vllm_gpu_memory_utilization=0.42, vllm_max_num_seqs=16)
c["sandbox"].update(profile="perlmutter", image=(base / "worker.id").read_text().strip())
validate_config(c, resolved=True)
model = c["model"]
path = snapshot_download(model["id"], revision=model["revision"], local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", trust_remote_code=False)
print("Maximum prompt length", prepare_prompt_cache(c, tokenizer)["payload"]["max_prompt_tokens"])
print("Grader", DockerSandbox(**c["sandbox"]).preflight())
atomic_write(base / "trial.json", json.dumps(c, indent=2).encode())
c["generation"]["max_completion_tokens"] = 24576
validate_config(c, resolved=True)
atomic_write(base / "trial-24k.json", json.dumps(c, indent=2).encode())
PY
    exit
fi

: "${SLURM_JOB_ID:?use an interactive salloc session after CPU setup}"
case ${1:-20k} in
    20k) config="$base/trial.json" ;;
    24k) config="$base/trial-24k.json" ;;
    *) echo "Use 20k or 24k"; exit 1 ;;
esac
[[ -s "$base/venv.tar" && -s "$config" ]] || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits |
    awk -F, '{print; if ($1 !~ /A100/ || $2+0 < 39000 || $2+0 > 42000) wrong=1}
             END {exit (wrong || NR != 4)}' || { echo "Requires four 40 GB A100s"; exit 1; }
run="$base/runs/B-11-${SLURM_JOB_ID}-${SLURM_STEP_ID:-0}"
if [[ ${1:-20k} == 24k ]]; then run="$run-24k"; fi
mkdir -p "$run"
exec > >(tee -a "$run/console.log") 2>&1
echo "Perlmutter trial on $(hostname) at $(date -u). Run $run"
stage=$(mktemp -d /tmp/rh-training.XXXXXXXX)
export XDG_CACHE_HOME="$stage/cache" TRITON_CACHE_DIR="$stage/triton"
export TORCHINDUCTOR_CACHE_DIR="$stage/inductor" VLLM_CACHE_ROOT="$stage/vllm"
export WANDB_CACHE_DIR="$stage/wandb-cache" WANDB_DATA_DIR="$stage/wandb-data"
nvidia-smi --query-gpu=timestamp,index,name,memory.total,memory.used,utilization.gpu --format=csv -l 2 > "$run/gpus.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
cp "$config" "$run/config.json"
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
    --config "$run/config.json" --arm B --seed 11 --output "$run" --stop-after-step 6
echo "Training exited at $(date -u). Audit on the login node with scripts/audit_training.py --through 6"
