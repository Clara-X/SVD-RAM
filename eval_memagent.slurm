#!/bin/bash
#SBATCH -J MEM-EVAL
#SBATCH -o /data2/group_王翔/xjh/projects/mrl/logs/MEM_%j.out
#SBATCH -e /data2/group_王翔/xjh/projects/mrl/logs/MEM_%j.err
#SBATCH -p L40
#SBATCH --qos=normal
#SBATCH --chdir=/data2/group_王翔/xjh/projects/mrl
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH -t 2-00:00:00

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="${NO_PROXY}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_PATCH_NVML_INDEX="${VLLM_PATCH_NVML_INDEX:-1}"

module load Anaconda3/2025.06
source /opt/Software/Anaconda3/etc/profile.d/conda.sh
EVAL_CONDA_ENV="${EVAL_CONDA_ENV:-/home/xjh/.conda/envs/memagent}"
conda activate "${EVAL_CONDA_ENV}"

PROJECT_ROOT=/data2/group_王翔/xjh/projects/mrl
MEMAGENT_ROOT=/data2/group_王翔/xjh/benchmarks/MemAgent
cd "${PROJECT_ROOT}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

pick_python_bin() {
  local requested="${1:-}"
  shift || true

  if [[ -n "${requested}" ]]; then
    printf '%s\n' "${requested}"
    return 0
  fi

  for candidate in "$@"; do
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  command -v python
}

resolve_model_path() {
  python - <<'PY' "$1"
import sys
from pathlib import Path

WEIGHT_INDEX_NAME = "model.safetensors.index.json"

raw = sys.argv[1]
path = Path(raw).expanduser()
if not path.is_dir():
    print(raw)
    raise SystemExit(0)

if (path / WEIGHT_INDEX_NAME).exists() or (path / "config.json").exists():
    print(path)
    raise SystemExit(0)

snapshots_dir = path / "snapshots"
refs_main = path / "refs" / "main"
if not snapshots_dir.is_dir():
    print(path)
    raise SystemExit(0)

snapshot_path = None
if refs_main.exists():
    commit_hash = refs_main.read_text(encoding="utf-8").strip()
    candidate = snapshots_dir / commit_hash
    if candidate.is_dir():
        snapshot_path = candidate

if snapshot_path is None:
    candidates = [item for item in snapshots_dir.iterdir() if item.is_dir()]
    if candidates:
        candidates.sort(key=lambda item: item.stat().st_mtime, reverse=True)
        snapshot_path = candidates[0]

print(snapshot_path if snapshot_path is not None else path)
PY
}

merge_model_if_missing() {
  local label="$1"
  local merge_mode="$2"
  local output_root="$3"
  shift 3

  local final_dir="${output_root}/${merge_mode}"
  if [[ -f "${final_dir}/config.json" ]]; then
    log "Reusing ${label} at ${final_dir}" >&2
    printf '%s\n' "${final_dir}"
    return 0
  fi

  log "Building ${label} -> ${final_dir}" >&2
  "${RAM_MERGE_PYTHON}" -u ram-main.py \
    --base_model "${BASE_MODEL}" \
    --task_models "${TASK_MODELS[@]}" \
    --merge_mode "${merge_mode}" \
    --skip_overlap_stats \
    --output_dir "${output_root}" \
    "$@" >&2

  if [[ ! -f "${final_dir}/config.json" ]]; then
    log "Expected merged model not found after build: ${final_dir}" >&2
    return 1
  fi

  printf '%s\n' "${final_dir}"
}

register_merge_model_if_available() {
  local tag="$1"
  local label="$2"
  local explicit_path="$3"
  local merge_mode="$4"
  local output_root="$5"
  shift 5

  local final_dir="${output_root}/${merge_mode}"
  local resolved_path=""

  if [[ -n "${explicit_path}" ]]; then
    if [[ -f "${explicit_path}/config.json" ]]; then
      resolved_path="${explicit_path}"
    else
      log "Skipping ${tag}: explicit path does not look like a saved model: ${explicit_path}"
      return 0
    fi
  elif [[ -f "${final_dir}/config.json" ]]; then
    resolved_path="${final_dir}"
  elif [[ "${BUILD_MISSING_MERGES}" == "1" ]]; then
    if resolved_path="$(merge_model_if_missing "${label}" "${merge_mode}" "${output_root}" "$@")"; then
      :
    else
      log "Skipping ${tag}: failed to build ${label} at ${final_dir}"
      return 0
    fi
  else
    log "Skipping ${tag}: merged model not found at ${final_dir}. Set BUILD_MISSING_MERGES=1 or provide an explicit path."
    return 0
  fi

  register_model "${tag}" "${resolved_path}"
}

register_model() {
  MODEL_TAGS+=("$1")
  MODEL_PATHS+=("$2")
}

RUN_ID="${SLURM_JOB_ID:-manual_$(date '+%Y%m%d_%H%M%S')}"
RESULT_ROOT="${PROJECT_ROOT}/eval_results/memagent/${RUN_ID}"
SUMMARY_TSV="${RESULT_ROOT}/summary.tsv"
mkdir -p "${RESULT_ROOT}"
printf 'model_tag\ttest\tnum_examples\tmean_f1\tmean_em\tmean_sub_em\tresult_path\tmodel_path\n' > "${SUMMARY_TSV}"

MEMAGENT_PYTHON="$(pick_python_bin "${MEMAGENT_PYTHON:-}" \
  "${EVAL_CONDA_ENV}/bin/python" \
  /home/xjh/.conda/envs/memagent/bin/python \
  /opt/Software/Anaconda3/envs/memagent/bin/python)"
RAM_MERGE_PYTHON="${RAM_MERGE_PYTHON:-/data2/group_王翔/xjh/projects/mrl/.conda/ram-svd/bin/python}"
MEMAGENT_HQA_TESTS="${MEMAGENT_HQA_TESTS:-50 100}"
MEMAGENT_SQUAD_TESTS="${MEMAGENT_SQUAD_TESTS:-32768 65536}"
MEMAGENT_RUN_HQA="${MEMAGENT_RUN_HQA:-1}"
MEMAGENT_RUN_SQUAD="${MEMAGENT_RUN_SQUAD:-1}"
MEMAGENT_API_MODE="${MEMAGENT_API_MODE:-recurrent}"
MEMAGENT_TENSOR_PARALLEL="${MEMAGENT_TENSOR_PARALLEL:-1}"
MEMAGENT_CONCURRENCY="${MEMAGENT_CONCURRENCY:-64}"
MEMAGENT_SERVE_PORT="${MEMAGENT_SERVE_PORT:-8000}"
MEMAGENT_DASH_PORT="${MEMAGENT_DASH_PORT:-8265}"
MEMAGENT_SERVE_HOST="${MEMAGENT_SERVE_HOST:-127.0.0.1}"
MEMAGENT_SERVER_BACKEND="${MEMAGENT_SERVER_BACKEND:-vllm-openai}"
MEMAGENT_VLLM_DTYPE="${MEMAGENT_VLLM_DTYPE:-bfloat16}"
MEMAGENT_VLLM_GPU_MEMORY_UTILIZATION="${MEMAGENT_VLLM_GPU_MEMORY_UTILIZATION:-0.9}"
MEMAGENT_VLLM_MAX_MODEL_LEN="${MEMAGENT_VLLM_MAX_MODEL_LEN:-32768}"
MEMAGENT_FALLBACK_LEGACY_ON_VLLM_FAILURE="${MEMAGENT_FALLBACK_LEGACY_ON_VLLM_FAILURE:-0}"
MEMAGENT_DATAROOT_HQA="${MEMAGENT_DATAROOT_HQA:-/data2/group_王翔/xjh/benchmarks/MemAgent/hotpotqa}"
MEMAGENT_DATAROOT_SQUAD="${MEMAGENT_DATAROOT_SQUAD:-${MEMAGENT_DATAROOT_HQA}}"
MEMAGENT_FORCE="${MEMAGENT_FORCE:-0}"
BUILD_MISSING_MERGES="${BUILD_MISSING_MERGES:-0}"
RAM_MODEL_PATH="${RAM_MODEL_PATH:-}"
RAM_PLUS_MODEL_PATH="${RAM_PLUS_MODEL_PATH:-}"
STRICT_EVAL="${STRICT_EVAL:-0}"

read -r -a HQA_TEST_ARRAY <<< "${MEMAGENT_HQA_TESTS}"
read -r -a SQUAD_TEST_ARRAY <<< "${MEMAGENT_SQUAD_TESTS}"

if [[ ! -d "${MEMAGENT_DATAROOT_HQA}" ]]; then
  log "HQA dataroot not found: ${MEMAGENT_DATAROOT_HQA}"
  exit 1
fi
if [[ ! -d "${MEMAGENT_DATAROOT_SQUAD}" ]]; then
  log "SQuAD dataroot not found: ${MEMAGENT_DATAROOT_SQUAD}"
  exit 1
fi

BASE_MODEL="$(resolve_model_path /backup/group_王翔/xjh/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/)"
TASK_MODELS=(
  "$(resolve_model_path /backup/group_王翔/xjh/huggingface/hub/models--Gen-Verse--ReasonFlux-Coder-7B/)"
  "$(resolve_model_path /backup/group_王翔/xjh/huggingface/hub/models--emrecanacikgoz--Qwen2.5-7B-Instruct-ToolRL-grpo-cold/)"
  "$(resolve_model_path /backup/group_王翔/xjh/huggingface/hub/models--BytedTsinghua-SIA--RL-MemoryAgent-7B/)"
)

MODEL_TAGS=()
MODEL_PATHS=()

register_model "base" "${BASE_MODEL}"
register_model "coder-specialist" "${TASK_MODELS[0]}"
register_model "tool-specialist" "${TASK_MODELS[1]}"
register_model "memory-specialist" "${TASK_MODELS[2]}"

RAM_MODEL_ROOT="${PROJECT_ROOT}/MergedModel/eval/ram_r1.0"
RAM_PLUS_MODEL_ROOT="${PROJECT_ROOT}/MergedModel/eval/ram_plus_r1.2"
register_merge_model_if_available "ram-r1.0" "RAM" "${RAM_MODEL_PATH}" "arm-r-v2" "${RAM_MODEL_ROOT}" --rescale_factor 1.0
register_merge_model_if_available "ram-r1.2" "RAM+" "${RAM_PLUS_MODEL_PATH}" "arm-r-v2" "${RAM_PLUS_MODEL_ROOT}" --rescale_factor 1.2

register_model "arm-svd-rank8-sim020" "${PROJECT_ROOT}/MergedModel/finalists/rank8_sim020/arm-svd"
register_model "arm-svd-rank4-sim020" "${PROJECT_ROOT}/MergedModel/finalists/rank4_sim020/arm-svd"

log "========== MemAgent Evaluation Setup =========="
log "MemAgent root: ${MEMAGENT_ROOT}"
log "MemAgent python: ${MEMAGENT_PYTHON}"
log "Build missing merges: ${BUILD_MISSING_MERGES}"
log "Result root: ${RESULT_ROOT}"
log "Run HQA: ${MEMAGENT_RUN_HQA} (tests: ${HQA_TEST_ARRAY[*]})"
log "Run SQuAD: ${MEMAGENT_RUN_SQUAD} (tests: ${SQUAD_TEST_ARRAY[*]})"
log "HQA dataroot: ${MEMAGENT_DATAROOT_HQA}"
log "SQuAD dataroot: ${MEMAGENT_DATAROOT_SQUAD}"
log "API mode: ${MEMAGENT_API_MODE}"
log "Server backend: ${MEMAGENT_SERVER_BACKEND}"
log "Serve endpoint: ${MEMAGENT_SERVE_HOST}:${MEMAGENT_SERVE_PORT}"
log "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
log "VLLM_WORKER_MULTIPROC_METHOD: ${VLLM_WORKER_MULTIPROC_METHOD}"
log "VLLM_PATCH_NVML_INDEX: ${VLLM_PATCH_NVML_INDEX}"
for idx in "${!MODEL_TAGS[@]}"; do
  printf '  [%02d] %s -> %s\n' "${idx}" "${MODEL_TAGS[$idx]}" "${MODEL_PATHS[$idx]}"
done
log "=============================================="

RUNNER_CMD=(
  "${MEMAGENT_PYTHON}"
  "${PROJECT_ROOT}/memagent_eval_runner.py"
  --memagent-root "${MEMAGENT_ROOT}"
  --output-root "${RESULT_ROOT}"
  --python-bin "${MEMAGENT_PYTHON}"
  --dataroot-hqa "${MEMAGENT_DATAROOT_HQA}"
  --dataroot-squad "${MEMAGENT_DATAROOT_SQUAD}"
  --run-hqa "${MEMAGENT_RUN_HQA}"
  --run-squad "${MEMAGENT_RUN_SQUAD}"
  --api-mode "${MEMAGENT_API_MODE}"
  --server-backend "${MEMAGENT_SERVER_BACKEND}"
  --fallback-legacy-on-vllm-failure "${MEMAGENT_FALLBACK_LEGACY_ON_VLLM_FAILURE}"
  --tensor-parallel "${MEMAGENT_TENSOR_PARALLEL}"
  --concurrency "${MEMAGENT_CONCURRENCY}"
  --serve-host "${MEMAGENT_SERVE_HOST}"
  --serve-port "${MEMAGENT_SERVE_PORT}"
  --dash-port "${MEMAGENT_DASH_PORT}"
  --vllm-dtype "${MEMAGENT_VLLM_DTYPE}"
  --vllm-gpu-memory-utilization "${MEMAGENT_VLLM_GPU_MEMORY_UTILIZATION}"
  --vllm-max-model-len "${MEMAGENT_VLLM_MAX_MODEL_LEN}"
  --hqa-tests "${HQA_TEST_ARRAY[@]}"
  --squad-tests "${SQUAD_TEST_ARRAY[@]}"
)

if [[ "${MEMAGENT_FORCE}" == "1" ]]; then
  RUNNER_CMD+=(--force)
fi

for idx in "${!MODEL_TAGS[@]}"; do
  RUNNER_CMD+=(--model-spec "${MODEL_TAGS[$idx]}=${MODEL_PATHS[$idx]}")
done

log "Running MemAgent runner..."
if "${RUNNER_CMD[@]}"; then
  SUMMARY_JSON="${RESULT_ROOT}/summary.json" \
  SUMMARY_TSV_PATH="${SUMMARY_TSV}" \
  python - <<'PY'
import json
import os
from pathlib import Path

summary_json = Path(os.environ["SUMMARY_JSON"])
summary_tsv = Path(os.environ["SUMMARY_TSV_PATH"])

if not summary_json.exists():
    raise SystemExit(0)

rows = json.loads(summary_json.read_text(encoding="utf-8"))
with summary_tsv.open("a", encoding="utf-8") as handle:
    for row in rows:
        handle.write(
            f"{row['tag']}\t{row['test']}\t{row['num_examples']}\t"
            f"{row['mean_f1']}\t{row['mean_em']}\t{row['mean_sub_em']}\t"
            f"{row['result_path']}\t{row['model_path']}\n"
        )
print(f"[MemSummary] wrote {len(rows)} rows to {summary_tsv}")
PY
else
  log "MemAgent runner failed."
  if [[ "${STRICT_EVAL}" == "1" ]]; then
    exit 1
  fi
fi

log "MemAgent evaluation finished."
log "Summary written to ${SUMMARY_TSV}"
