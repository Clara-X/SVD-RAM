#!/bin/bash
#SBATCH -J TOOL-EVAL
#SBATCH -o /data2/group_王翔/xjh/projects/mrl/logs/TOOL_%j.out
#SBATCH -e /data2/group_王翔/xjh/projects/mrl/logs/TOOL_%j.err
#SBATCH -p L40
#SBATCH --qos=normal
#SBATCH --chdir=/data2/group_王翔/xjh/projects/mrl
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH -t 2-00:00:00

set -u

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="${NO_PROXY}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_PATCH_NVML_INDEX="${VLLM_PATCH_NVML_INDEX:-0}"

module load Anaconda3/2025.06
source /opt/Software/Anaconda3/etc/profile.d/conda.sh
EVAL_CONDA_ENV="${EVAL_CONDA_ENV:-/data2/group_王翔/xjh/projects/mrl/.conda/ram-svd}"
# Some conda activate hooks read unset vars (e.g., MKL_INTERFACE_LAYER).
set +u
conda activate "${EVAL_CONDA_ENV}"
set -u

PROJECT_ROOT=/data2/group_王翔/xjh/projects/mrl
BFCL_ROOT=/data2/group_王翔/xjh/benchmarks/gorilla/berkeley-function-call-leaderboard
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

ACTIVE_SERVER_PID=""

stop_openai_server() {
  if [[ -z "${ACTIVE_SERVER_PID}" ]]; then
    return 0
  fi

  if kill -0 "${ACTIVE_SERVER_PID}" 2>/dev/null; then
    kill -INT "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    sleep 2
    if kill -0 "${ACTIVE_SERVER_PID}" 2>/dev/null; then
      kill -KILL "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    fi
  fi
  ACTIVE_SERVER_PID=""
}

trap stop_openai_server EXIT

wait_for_openai_server() {
  local host="$1"
  local port="$2"
  local timeout_s="$3"
  local server_pid="$4"
  local server_log="$5"
  local models_json=""

  local end_ts=$((SECONDS + timeout_s))
  while (( SECONDS < end_ts )); do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      log "ToolUse server exited early with pid=${server_pid}."
      if [[ -f "${server_log}" ]]; then
        tail -n 120 "${server_log}" || true
      fi
      return 1
    fi

    models_json="$(curl -sS --max-time 5 "http://${host}:${port}/v1/models" 2>/dev/null || true)"
    if command -v rg >/dev/null 2>&1; then
      if printf '%s' "${models_json}" | rg -q '"id"'; then
        return 0
      fi
    else
      if printf '%s' "${models_json}" | grep -q '"id"'; then
        return 0
      fi
    fi

    sleep 3
  done

  log "Timed out waiting for ToolUse server at http://${host}:${port}/v1/models"
  if [[ -f "${server_log}" ]]; then
    tail -n 120 "${server_log}" || true
  fi
  return 1
}

start_openai_server() {
  local model_path="$1"
  local served_model_name="$2"
  local server_log="$3"
  local server_pythonpath="${PROJECT_ROOT}"
  if [[ -n "${PYTHONPATH:-}" ]]; then
    server_pythonpath="${PROJECT_ROOT}:${PYTHONPATH}"
  fi

  stop_openai_server

  local cmd=(
    "${SERVE_PYTHON}"
    "${PROJECT_ROOT}/vllm_api_server_compat.py"
    --model "${model_path}"
    --served-model-name "${served_model_name}"
    --host "${TOOLUSE_SERVE_HOST}"
    --port "${TOOLUSE_SERVE_PORT}"
    --tensor-parallel-size "${TOOLUSE_TENSOR_PARALLEL}"
    --dtype "${TOOLUSE_VLLM_DTYPE}"
    --gpu-memory-utilization "${TOOLUSE_VLLM_GPU_MEMORY_UTILIZATION}"
  )
  if [[ "${TOOLUSE_VLLM_MAX_MODEL_LEN}" -gt 0 ]]; then
    cmd+=(--max-model-len "${TOOLUSE_VLLM_MAX_MODEL_LEN}")
  fi

  log "Starting ToolUse server: ${cmd[*]}"
  log "ToolUse server PYTHONPATH: ${server_pythonpath}"
  PYTHONPATH="${server_pythonpath}" "${cmd[@]}" >"${server_log}" 2>&1 &
  ACTIVE_SERVER_PID="$!"

  wait_for_openai_server \
    "${TOOLUSE_SERVE_HOST}" \
    "${TOOLUSE_SERVE_PORT}" \
    "${TOOLUSE_SERVER_TIMEOUT}" \
    "${ACTIVE_SERVER_PID}" \
    "${server_log}"
}

append_failure_row() {
  local model_tag="$1"
  local model_path="$2"
  local reason="$3"
  local model_root="$4"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${model_tag}" "failed" "" "" "" "" "" "" "${model_path}" \
    "${model_root}/bfcl_project/result" "${model_root}/bfcl_project/score" "${reason}" >> "${SUMMARY_TSV}"
}

run_tooluse_for_model() {
  local model_tag="$1"
  local model_path="$2"
  local model_root="${RESULT_ROOT}/${model_tag}"
  local model_bfcl_root="${model_root}/bfcl_project"
  local model_log="${model_root}/tooluse.log"
  local server_log="${model_root}/server.log"

  mkdir -p "${model_root}"
  : > "${model_log}"

  if [[ ! -d "${model_path}" || ! -f "${model_path}/config.json" ]]; then
    log "[ToolUse] ${model_tag}: invalid model path ${model_path}"
    append_failure_row "${model_tag}" "${model_path}" "invalid-model-path" "${model_root}"
    return 1
  fi

  rm -rf "${model_bfcl_root}"
  mkdir -p "${model_bfcl_root}"

  if ! start_openai_server "${model_path}" "${BFCL_SERVED_MODEL_NAME}" "${server_log}"; then
    append_failure_row "${model_tag}" "${model_path}" "server-start-failed" "${model_root}"
    return 1
  fi

  log "[ToolUse] ${model_tag}: bfcl generate"
  if ! (
    cd "${BFCL_ROOT}" && \
    PYTHONPATH="${BFCL_ROOT}:${PYTHONPATH:-}" \
    BFCL_PROJECT_ROOT="${model_bfcl_root}" \
    REMOTE_OPENAI_BASE_URL="http://${TOOLUSE_SERVE_HOST}:${TOOLUSE_SERVE_PORT}/v1" \
    REMOTE_OPENAI_API_KEY="${TOOLUSE_REMOTE_API_KEY}" \
    REMOTE_OPENAI_TOKENIZER_PATH="${model_path}" \
    LOCAL_SERVER_ENDPOINT="${TOOLUSE_SERVE_HOST}" \
    LOCAL_SERVER_PORT="${TOOLUSE_SERVE_PORT}" \
    "${BFCL_PYTHON}" -m bfcl_eval generate \
      --model "${BFCL_MODEL_PROFILE}" \
      --test-category "${TOOLUSE_TEST_CATEGORIES}" \
      --skip-server-setup \
      --num-threads "${BFCL_NUM_THREADS}" >> "${model_log}" 2>&1
  ); then
    log "[ToolUse] ${model_tag}: bfcl generate failed."
    tail -n 120 "${model_log}" || true
    stop_openai_server
    append_failure_row "${model_tag}" "${model_path}" "bfcl-generate-failed" "${model_root}"
    return 1
  fi

  log "[ToolUse] ${model_tag}: bfcl evaluate"
  if ! (
    cd "${BFCL_ROOT}" && \
    PYTHONPATH="${BFCL_ROOT}:${PYTHONPATH:-}" \
    BFCL_PROJECT_ROOT="${model_bfcl_root}" \
    REMOTE_OPENAI_BASE_URL="http://${TOOLUSE_SERVE_HOST}:${TOOLUSE_SERVE_PORT}/v1" \
    REMOTE_OPENAI_API_KEY="${TOOLUSE_REMOTE_API_KEY}" \
    REMOTE_OPENAI_TOKENIZER_PATH="${model_path}" \
    LOCAL_SERVER_ENDPOINT="${TOOLUSE_SERVE_HOST}" \
    LOCAL_SERVER_PORT="${TOOLUSE_SERVE_PORT}" \
    "${BFCL_PYTHON}" -m bfcl_eval evaluate \
      --model "${BFCL_MODEL_PROFILE}" \
      --test-category "${TOOLUSE_TEST_CATEGORIES}" >> "${model_log}" 2>&1
  ); then
    log "[ToolUse] ${model_tag}: bfcl evaluate failed."
    tail -n 120 "${model_log}" || true
    stop_openai_server
    append_failure_row "${model_tag}" "${model_path}" "bfcl-evaluate-failed" "${model_root}"
    return 1
  fi

  stop_openai_server

  TOOLUSE_MODEL_ROOT="${model_root}" \
  TOOLUSE_MODEL_TAG="${model_tag}" \
  TOOLUSE_MODEL_PATH="${model_path}" \
  TOOLUSE_SUMMARY_TSV="${SUMMARY_TSV}" \
  "${BFCL_PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

model_root = Path(os.environ["TOOLUSE_MODEL_ROOT"])
model_tag = os.environ["TOOLUSE_MODEL_TAG"]
model_path = os.environ["TOOLUSE_MODEL_PATH"]
summary_tsv = Path(os.environ["TOOLUSE_SUMMARY_TSV"])

score_root = model_root / "bfcl_project" / "score"
result_root = model_root / "bfcl_project" / "result"
live_csv = score_root / "data_live.csv"
non_live_csv = score_root / "data_non_live.csv"

status = "ok"
reason = ""

def clean(v):
    if pd.isna(v):
        return ""
    return str(v)

if not live_csv.exists() or not non_live_csv.exists():
    status = "failed"
    reason = "missing-score-csv"
    live_para = live_p_mul = non_live_para = non_live_p_mul = ""
    live_overall = non_live_overall = ""
else:
    live_df = pd.read_csv(live_csv)
    non_live_df = pd.read_csv(non_live_csv)
    if live_df.empty or non_live_df.empty:
        status = "failed"
        reason = "empty-score-csv"
        live_para = live_p_mul = non_live_para = non_live_p_mul = ""
        live_overall = non_live_overall = ""
    else:
        live_row = live_df.iloc[0]
        non_live_row = non_live_df.iloc[0]
        live_para = clean(live_row.get("Python Parallel AST", ""))
        live_p_mul = clean(live_row.get("Python Parallel Multiple AST", ""))
        non_live_para = clean(non_live_row.get("Parallel AST", ""))
        non_live_p_mul = clean(non_live_row.get("Parallel Multiple AST", ""))
        live_overall = clean(live_row.get("Live Overall Acc", ""))
        non_live_overall = clean(non_live_row.get("Non-Live Overall Acc", ""))

summary_payload = {
    "model_tag": model_tag,
    "model_path": model_path,
    "status": status,
    "reason": reason,
    "live_para": live_para,
    "live_p_mul": live_p_mul,
    "non_live_para": non_live_para,
    "non_live_p_mul": non_live_p_mul,
    "live_overall": live_overall,
    "non_live_overall": non_live_overall,
    "result_root": str(result_root),
    "score_root": str(score_root),
}
(model_root / "summary.json").write_text(
    json.dumps(summary_payload, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

with summary_tsv.open("a", encoding="utf-8") as handle:
    handle.write(
        f"{model_tag}\t{status}\t{live_para}\t{live_p_mul}\t"
        f"{non_live_para}\t{non_live_p_mul}\t{live_overall}\t{non_live_overall}\t"
        f"{model_path}\t{result_root}\t{score_root}\t{reason}\n"
    )
print(
    f"[ToolUseSummary] model={model_tag} status={status} "
    f"live_para={live_para} live_p_mul={live_p_mul} "
    f"non_live_para={non_live_para} non_live_p_mul={non_live_p_mul}"
)
PY
}

RUN_ID="${SLURM_JOB_ID:-manual_$(date '+%Y%m%d_%H%M%S')}"
RESULT_ROOT="${PROJECT_ROOT}/eval_results/tooluse/${RUN_ID}"
SUMMARY_TSV="${RESULT_ROOT}/summary.tsv"
mkdir -p "${RESULT_ROOT}"
printf 'model_tag\tstatus\tlive_para\tlive_p_mul\tnon_live_para\tnon_live_p_mul\tlive_overall\tnon_live_overall\tmodel_path\tbfcl_result_dir\tbfcl_score_dir\treason\n' > "${SUMMARY_TSV}"

SERVE_PYTHON="$(pick_python_bin "${SERVE_PYTHON:-}" \
  /home/xjh/.conda/envs/memagent/bin/python \
  /opt/Software/Anaconda3/envs/memagent/bin/python)"
BFCL_PYTHON="$(pick_python_bin "${BFCL_PYTHON:-}" \
  /home/xjh/.conda/envs/bfcl/bin/python \
  /opt/Software/Anaconda3/envs/bfcl/bin/python)"
RAM_MERGE_PYTHON="${RAM_MERGE_PYTHON:-/data2/group_王翔/xjh/projects/mrl/.conda/ram-svd/bin/python}"
BUILD_MISSING_MERGES="${BUILD_MISSING_MERGES:-0}"
RAM_MODEL_PATH="${RAM_MODEL_PATH:-}"
RAM_PLUS_MODEL_PATH="${RAM_PLUS_MODEL_PATH:-}"
STRICT_EVAL="${STRICT_EVAL:-0}"

TOOLUSE_SERVE_HOST="${TOOLUSE_SERVE_HOST:-127.0.0.1}"
TOOLUSE_SERVE_PORT="${TOOLUSE_SERVE_PORT:-1053}"
TOOLUSE_SERVER_TIMEOUT="${TOOLUSE_SERVER_TIMEOUT:-900}"
TOOLUSE_TENSOR_PARALLEL="${TOOLUSE_TENSOR_PARALLEL:-1}"
TOOLUSE_VLLM_DTYPE="${TOOLUSE_VLLM_DTYPE:-bfloat16}"
TOOLUSE_VLLM_GPU_MEMORY_UTILIZATION="${TOOLUSE_VLLM_GPU_MEMORY_UTILIZATION:-0.85}"
TOOLUSE_VLLM_MAX_MODEL_LEN="${TOOLUSE_VLLM_MAX_MODEL_LEN:-32768}"
TOOLUSE_TEST_CATEGORIES="${TOOLUSE_TEST_CATEGORIES:-parallel,parallel_multiple,live_parallel,live_parallel_multiple}"
BFCL_NUM_THREADS="${BFCL_NUM_THREADS:-16}"
BFCL_MODEL_PROFILE="${BFCL_MODEL_PROFILE:-Qwen/Qwen3-8B-FC}"
TOOLUSE_REMOTE_API_KEY="${TOOLUSE_REMOTE_API_KEY:-EMPTY}"
BFCL_SERVED_MODEL_NAME="${BFCL_SERVED_MODEL_NAME:-}"

if [[ ! -d "${BFCL_ROOT}" ]]; then
  log "BFCL root not found: ${BFCL_ROOT}"
  exit 1
fi

if ! PYTHONPATH="${BFCL_ROOT}:${PYTHONPATH:-}" "${BFCL_PYTHON}" - <<'PY'; then
import bfcl_eval  # noqa: F401
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING  # noqa: F401
PY
  log "BFCL python environment is not ready. Suggested fix:"
  log "  cd ${BFCL_ROOT} && ${BFCL_PYTHON} -m pip install -e .[oss_eval_vllm] soundfile"
  exit 1
fi

if [[ -z "${BFCL_SERVED_MODEL_NAME}" ]]; then
  BFCL_SERVED_MODEL_NAME="$(
    PYTHONPATH="${BFCL_ROOT}:${PYTHONPATH:-}" "${BFCL_PYTHON}" - <<'PY' "${BFCL_MODEL_PROFILE}"
import sys
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING

profile = sys.argv[1]
cfg = MODEL_CONFIG_MAPPING.get(profile)
if cfg is None:
    print(profile)
else:
    print(cfg.model_name)
PY
  )"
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

log "========== ToolUse Evaluation Setup =========="
log "BFCL root: ${BFCL_ROOT}"
log "BFCL python: ${BFCL_PYTHON}"
log "Serve python: ${SERVE_PYTHON}"
log "RAM merge python: ${RAM_MERGE_PYTHON}"
log "BFCL model profile: ${BFCL_MODEL_PROFILE}"
log "BFCL served model name: ${BFCL_SERVED_MODEL_NAME}"
log "BFCL test categories: ${TOOLUSE_TEST_CATEGORIES}"
log "Result root: ${RESULT_ROOT}"
log "Strict eval: ${STRICT_EVAL}"
log "Build missing merges: ${BUILD_MISSING_MERGES}"
for idx in "${!MODEL_TAGS[@]}"; do
  printf '  [%02d] %s -> %s\n' "${idx}" "${MODEL_TAGS[$idx]}" "${MODEL_PATHS[$idx]}"
done
log "=============================================="

for idx in "${!MODEL_TAGS[@]}"; do
  model_tag="${MODEL_TAGS[$idx]}"
  model_path="${MODEL_PATHS[$idx]}"

  log "[ToolUse] model=${model_tag}"
  if run_tooluse_for_model "${model_tag}" "${model_path}"; then
    :
  else
    log "[ToolUse] model=${model_tag} failed."
    if [[ "${STRICT_EVAL}" == "1" ]]; then
      exit 1
    fi
  fi
done

log "ToolUse evaluation finished."
log "Summary written to ${SUMMARY_TSV}"
