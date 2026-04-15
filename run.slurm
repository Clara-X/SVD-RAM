#!/bin/bash
#SBATCH -J SVD-RAM-V2-R2
#SBATCH -o /data2/group_王翔/xjh/projects/mrl/logs/SVD_%j.out
#SBATCH -e /data2/group_王翔/xjh/projects/mrl/logs/SVD_%j.err
#SBATCH -p L40
#SBATCH --qos=normal
#SBATCH --chdir=/data2/group_王翔/xjh/projects/mrl
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 1-00:00:00

set -euo pipefail

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

module load Anaconda3/2025.06
source /opt/Software/Anaconda3/etc/profile.d/conda.sh
# conda activate scripts may reference unset vars (e.g., MKL_INTERFACE_LAYER),
# which conflicts with `set -u`. Temporarily disable nounset around activation.
set +u
conda activate /data2/group_王翔/xjh/projects/mrl/.conda/ram-svd
set -u

PROJECT_ROOT=/data2/group_王翔/xjh/projects/mrl
cd "${PROJECT_ROOT}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

BASE_MODEL=/backup/group_王翔/xjh/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/
TASK_MODELS=(
  /backup/group_王翔/xjh/huggingface/hub/models--Gen-Verse--ReasonFlux-Coder-7B/
  /backup/group_王翔/xjh/huggingface/hub/models--emrecanacikgoz--Qwen2.5-7B-Instruct-ToolRL-grpo-cold/
  /backup/group_王翔/xjh/huggingface/hub/models--BytedTsinghua-SIA--RL-MemoryAgent-7B/
)

# 0: 只保存 diagnostics（默认，先筛参）
# 1: 写完整 merged checkpoint
BUILD_FULL_MODELS="${BUILD_FULL_MODELS:-0}"
OUTPUT_BASE="${OUTPUT_BASE:-./MergedModel/ablations_v2_round2}"

# TAG RANK SUBSPACE_SIM PRIVATE_SCALE ADAPT_Q ADAPT_FLOOR ADAPT_CEIL MIN_AGENTS MIN_SUPPORT PRIVATE_MODE
ABLATIONS=(
  "v2r2_rank8_sim012_adaptq75_floor002_ceil015_ram         8 0.12 0.50 0.75 0.02 0.15 2 0.67 ram"
  "v2r2_rank8_sim008_adaptq75_floor001_ceil012_ram         8 0.08 0.50 0.75 0.01 0.12 2 0.67 ram"
  "v2r2_rank8_sim005_adaptq50_floor001_ceil010_ram         8 0.05 0.50 0.50 0.01 0.10 2 0.67 ram"
  "v2r2_rank8_sim012_noadapt_ram                            8 0.12 0.50 0.00 0.01 0.15 2 0.67 ram"
  "v2r2_rank4_sim012_adaptq75_floor002_ceil015_ram         4 0.12 0.50 0.75 0.02 0.15 2 0.67 ram"
  "v2r2_rank8_sim012_adaptq75_floor002_ceil015_atom        8 0.12 0.50 0.75 0.02 0.15 2 0.67 atom"
  "v2r2_rank8_sim012_adaptq75_floor002_ceil015_support050  8 0.12 0.50 0.75 0.02 0.15 2 0.50 ram"
)

log "========== Running ARM-SVD v2 Ablations =========="
log "Build full models: ${BUILD_FULL_MODELS}"
log "Output base: ${OUTPUT_BASE}"
log "Base model: ${BASE_MODEL}"
printf 'Task models:\n'
printf '  %s\n' "${TASK_MODELS[@]}"
echo

for entry in "${ABLATIONS[@]}"; do
  read -r TAG SVD_MAX_RANK SUBSPACE_SIM_THRESHOLD PRIVATE_SCALE ADAPT_Q ADAPT_FLOOR ADAPT_CEIL SHARED_MIN_AGENTS SHARED_MIN_SUPPORT PRIVATE_MODE <<< "${entry}"
  OUTPUT_ROOT="${OUTPUT_BASE}/${TAG}"
  EXTRA_ARGS=()
  if [[ "${BUILD_FULL_MODELS}" != "1" ]]; then
    EXTRA_ARGS+=(--save_diagnostics_only)
  fi

  log "========== Running ${TAG} =========="
  log "rank=${SVD_MAX_RANK} sim=${SUBSPACE_SIM_THRESHOLD} private_scale=${PRIVATE_SCALE} adapt_q=${ADAPT_Q} support=${SHARED_MIN_SUPPORT} private_mode=${PRIVATE_MODE}"

  python -u ram-main.py \
    --base_model "${BASE_MODEL}" \
    --task_models "${TASK_MODELS[@]}" \
    --merge_mode arm-svd \
    --skip_overlap_stats \
    --svd_max_rank "${SVD_MAX_RANK}" \
    --subspace_sim_threshold "${SUBSPACE_SIM_THRESHOLD}" \
    --private_scale "${PRIVATE_SCALE}" \
    --adaptive_subspace_quantile "${ADAPT_Q}" \
    --adaptive_subspace_floor "${ADAPT_FLOOR}" \
    --adaptive_subspace_ceiling "${ADAPT_CEIL}" \
    --shared_min_agents "${SHARED_MIN_AGENTS}" \
    --shared_min_support "${SHARED_MIN_SUPPORT}" \
    --private_merge_mode "${PRIVATE_MODE}" \
    --output_dir "${OUTPUT_ROOT}" \
    "${EXTRA_ARGS[@]}"

  DIAG_PATH="${OUTPUT_ROOT}/arm-svd/arm-svd_diagnostics.json"
  if [[ -f "${DIAG_PATH}" ]]; then
    python - <<'PY' "${DIAG_PATH}" "${TAG}"
import json
import sys

diag_path = sys.argv[1]
tag = sys.argv[2]
with open(diag_path, "r", encoding="utf-8") as handle:
    payload = json.load(handle)
stats = payload["global"]
print(
    f"[AblationSummary] {tag}: "
    f"shared_clusters={stats.get('shared_clusters', 0)}, "
    f"shared_rejected={stats.get('shared_rejected_clusters', 0)}, "
    f"shared_atoms={stats.get('shared_atoms', 0)}, "
    f"private_atoms={stats.get('private_atoms', 0)}, "
    f"mean_rank={stats.get('mean_effective_rank', 0.0):.4f}, "
    f"mean_sim={stats.get('mean_abs_similarity', 0.0):.4f}, "
    f"mean_eff_thr={stats.get('mean_effective_subspace_threshold', 0.0):.4f}, "
    f"mean_gate={stats.get('mean_shared_gate', 0.0):.4f}, "
    f"raw_threshold_pairs={stats.get('raw_threshold_pairs', 0)}/{stats.get('raw_cross_agent_pairs', 0)}"
)
PY
  else
    log "[AblationSummary] ${TAG}: diagnostics file not found at ${DIAG_PATH}"
  fi

  log "========== Finished ${TAG} =========="
  echo
done

log "========== All ARM-SVD v2 Ablations Finished =========="
