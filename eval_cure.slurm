#!/bin/bash
#SBATCH -J CURE-EVAL
#SBATCH -o /data2/group_王翔/xjh/projects/mrl/logs/CURE_%j.out
#SBATCH -e /data2/group_王翔/xjh/projects/mrl/logs/CURE_%j.err
#SBATCH -p RTX4090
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

module load Anaconda3/2025.06
source /opt/Software/Anaconda3/etc/profile.d/conda.sh
conda activate /data2/group_王翔/xjh/projects/mrl/.conda/ram-svd

PROJECT_ROOT=/data2/group_王翔/xjh/projects/mrl
CURE_ROOT=/data2/group_王翔/xjh/benchmarks/CURE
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
  python -u ram-main.py \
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

prepare_model_path_for_cure() {
  local model_tag="$1"
  local model_path="$2"
  local compat_root="${RESULT_ROOT}/_compat_models"
  local compat_dir="${compat_root}/${model_tag}"
  mkdir -p "${compat_root}"

  CURE_ORIG_MODEL_PATH="${model_path}" \
  CURE_COMPAT_MODEL_PATH="${compat_dir}" \
  python - <<'PY'
import json
import os
import shutil
from pathlib import Path

orig = Path(os.environ["CURE_ORIG_MODEL_PATH"]).expanduser()
compat = Path(os.environ["CURE_COMPAT_MODEL_PATH"]).expanduser()
tok_cfg = orig / "tokenizer_config.json"

if not tok_cfg.exists():
    print(orig)
    raise SystemExit(0)

try:
    payload = json.loads(tok_cfg.read_text(encoding="utf-8"))
except Exception:
    print(orig)
    raise SystemExit(0)

extra = payload.get("extra_special_tokens")
if not isinstance(extra, list):
    print(orig)
    raise SystemExit(0)

compat.mkdir(parents=True, exist_ok=True)
for child in list(compat.iterdir()):
    if child.is_symlink() or child.is_file():
        child.unlink()
    else:
        shutil.rmtree(child)

for child in orig.iterdir():
    if child.name == "tokenizer_config.json":
        continue
    (compat / child.name).symlink_to(child)

payload.pop("extra_special_tokens", None)
(compat / "tokenizer_config.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(compat)
PY
}

RUN_ID="${SLURM_JOB_ID:-manual_$(date '+%Y%m%d_%H%M%S')}"
RESULT_ROOT="${PROJECT_ROOT}/eval_results/cure/${RUN_ID}"
SUMMARY_TSV="${RESULT_ROOT}/summary.tsv"
mkdir -p "${RESULT_ROOT}"
printf 'dataset\tmodel_tag\tstatus\tcode_acc\tcode_acc_acc\tresult_file\tmodel_path\n' > "${SUMMARY_TSV}"

CURE_PYTHON="$(pick_python_bin "${CURE_PYTHON:-}" \
  /home/xjh/.conda/envs/cure/bin/python \
  /opt/Software/Anaconda3/envs/cure/bin/python)"
CURE_DATASETS="${CURE_DATASETS:-LiveBench LiveCodeBench}"
CURE_SINGLE_EVAL="${CURE_SINGLE_EVAL:-True}"
CURE_GPU_GROUPS="${CURE_GPU_GROUPS:-[[0]]}"
CURE_MAX_MODEL_LEN="${CURE_MAX_MODEL_LEN:-20000}"
CURE_MAX_GENERATION_TOKEN="${CURE_MAX_GENERATION_TOKEN:-10000}"
CURE_TEMP="${CURE_TEMP:-0.8}"
CURE_K_CODE="${CURE_K_CODE:-4}"
CURE_K_CASE="${CURE_K_CASE:-4}"
CURE_SCALE_TUPLE_LIST="${CURE_SCALE_TUPLE_LIST:-[(2, 2), (4, 4)]}"
BUILD_MISSING_MERGES="${BUILD_MISSING_MERGES:-0}"
RAM_MODEL_PATH="${RAM_MODEL_PATH:-}"
RAM_PLUS_MODEL_PATH="${RAM_PLUS_MODEL_PATH:-}"
STRICT_EVAL="${STRICT_EVAL:-0}"

read -r -a DATASET_ARRAY <<< "${CURE_DATASETS}"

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

log "========== CURE Evaluation Setup =========="
log "CURE root: ${CURE_ROOT}"
log "CURE python: ${CURE_PYTHON}"
log "Build missing merges: ${BUILD_MISSING_MERGES}"
log "Datasets: ${DATASET_ARRAY[*]}"
log "Result root: ${RESULT_ROOT}"
for idx in "${!MODEL_TAGS[@]}"; do
  printf '  [%02d] %s -> %s\n' "${idx}" "${MODEL_TAGS[$idx]}" "${MODEL_PATHS[$idx]}"
done
log "==========================================="

for dataset in "${DATASET_ARRAY[@]}"; do
  for idx in "${!MODEL_TAGS[@]}"; do
    model_tag="${MODEL_TAGS[$idx]}"
    model_path="${MODEL_PATHS[$idx]}"
    model_eval_path="$(prepare_model_path_for_cure "${model_tag}" "${model_path}")"
    model_result_dir="${RESULT_ROOT}/${dataset}/${model_tag}"
    mkdir -p "${model_result_dir}"

    if [[ "${model_eval_path}" != "${model_path}" ]]; then
      log "[CURE] dataset=${dataset} model=${model_tag} uses tokenizer-compat path: ${model_eval_path}"
    fi
    log "[CURE] dataset=${dataset} model=${model_tag}"
    if (
      cd "${CURE_ROOT}/evaluation" && \
      CUDA_VISIBLE_DEVICES=0 "${CURE_PYTHON}" eval.py \
        --use_api False \
        --single_eval "${CURE_SINGLE_EVAL}" \
        --pretrained_model "${model_eval_path}" \
        --dataset "${dataset}" \
        --gpu_groups "${CURE_GPU_GROUPS}" \
        --max_model_len "${CURE_MAX_MODEL_LEN}" \
        --max_generation_token "${CURE_MAX_GENERATION_TOKEN}" \
        --temp "${CURE_TEMP}" \
        --k_code "${CURE_K_CODE}" \
        --k_case "${CURE_K_CASE}" \
        --scale_tuple_list "${CURE_SCALE_TUPLE_LIST}"
    ); then
      MODEL_PATH_FOR_RESULT="${model_path}" \
      MODEL_EVAL_PATH_FOR_RESULT="${model_eval_path}" \
      DATASET_NAME="${dataset}" \
      MODEL_TAG_NAME="${model_tag}" \
      RESULT_DIR="${model_result_dir}" \
      SUMMARY_TSV_PATH="${SUMMARY_TSV}" \
      python - <<'PY'
import json
import os
import re
import shutil
from pathlib import Path

model_path = os.environ["MODEL_PATH_FOR_RESULT"]
model_eval_path = os.environ["MODEL_EVAL_PATH_FOR_RESULT"]
dataset = os.environ["DATASET_NAME"]
model_tag = os.environ["MODEL_TAG_NAME"]
result_dir = Path(os.environ["RESULT_DIR"])
summary_tsv = Path(os.environ["SUMMARY_TSV_PATH"])
cure_root = Path("/data2/group_王翔/xjh/benchmarks/CURE/evaluation")
safe_model = model_eval_path.replace("/", ".")
result_file = cure_root / "results" / f"results-eval-{safe_model}-final_eval.txt"

if not result_file.exists():
    with summary_tsv.open("a", encoding="utf-8") as handle:
        handle.write(f"{dataset}\t{model_tag}\tmissing-result\t\t\t{result_file}\t{model_path}\n")
    raise SystemExit(0)

text = result_file.read_text(encoding="utf-8", errors="ignore")
code_matches = re.findall(
    r"code acc .*?: ([-+0-9.eE]+)\s*\ncode accumulate acc .*?: ([-+0-9.eE]+)",
    text,
)
avg_len_matches = re.findall(r"code average response length: ([-+0-9.eE]+)", text)

code_acc = code_matches[-1][0] if code_matches else ""
code_acc_acc = code_matches[-1][1] if code_matches else ""
code_avg_len = avg_len_matches[-1] if avg_len_matches else ""

copied_result = result_dir / "cure_result.txt"
shutil.copy2(result_file, copied_result)
summary_payload = {
    "dataset": dataset,
    "model_tag": model_tag,
    "model_path": model_path,
    "model_eval_path": model_eval_path,
    "result_file": str(result_file),
    "copied_result": str(copied_result),
    "code_acc": code_acc,
    "code_acc_acc": code_acc_acc,
    "code_avg_len": code_avg_len,
}
with (result_dir / "summary.json").open("w", encoding="utf-8") as handle:
    json.dump(summary_payload, handle, ensure_ascii=False, indent=2)

with summary_tsv.open("a", encoding="utf-8") as handle:
    handle.write(
        f"{dataset}\t{model_tag}\tok\t{code_acc}\t{code_acc_acc}\t{result_file}\t{model_path}\n"
    )

print(
    f"[CURESummary] dataset={dataset} model={model_tag} "
    f"code_acc={code_acc} code_acc_acc={code_acc_acc} avg_len={code_avg_len}"
)
PY
    else
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${dataset}" "${model_tag}" "failed" "" "" "" "${model_path}" >> "${SUMMARY_TSV}"
      log "[CURE] dataset=${dataset} model=${model_tag} failed."
      if [[ "${STRICT_EVAL}" == "1" ]]; then
        exit 1
      fi
    fi
  done
done

log "CURE evaluation finished."
log "Summary written to ${SUMMARY_TSV}"
