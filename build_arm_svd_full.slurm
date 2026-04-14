#!/bin/bash
#SBATCH -J ARM-SVD-BUILD
#SBATCH -o /data2/group_王翔/xjh/projects/mrl/logs/BUILD_%j.out
#SBATCH -e /data2/group_王翔/xjh/projects/mrl/logs/BUILD_%j.err
#SBATCH -p RTX4090
#SBATCH --qos=normal
#SBATCH --chdir=/data2/group_王翔/xjh/projects/mrl
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 1-00:00:00

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

module load Anaconda3/2025.06
source /opt/Software/Anaconda3/etc/profile.d/conda.sh
conda activate /data2/group_王翔/xjh/projects/mrl/.conda/ram-svd

cd /data2/group_王翔/xjh/projects/mrl

BASE_MODEL=/backup/group_王翔/xjh/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/
TASK_MODELS=(
  /backup/group_王翔/xjh/huggingface/hub/models--Gen-Verse--ReasonFlux-Coder-7B/
  /backup/group_王翔/xjh/huggingface/hub/models--emrecanacikgoz--Qwen2.5-7B-Instruct-ToolRL-grpo-cold/
  /backup/group_王翔/xjh/huggingface/hub/models--BytedTsinghua-SIA--RL-MemoryAgent-7B/
)

CANDIDATES=(
  "rank8_sim020 8 0.02"
  "rank4_sim020 4 0.02"
)

echo "========== Building Full ARM-SVD Models =========="
echo "Base model: ${BASE_MODEL}"
printf 'Task models:\n'
printf '  %s\n' "${TASK_MODELS[@]}"
echo

for entry in "${CANDIDATES[@]}"; do
  read -r TAG SVD_MAX_RANK SUBSPACE_SIM_THRESHOLD <<< "${entry}"
  OUTPUT_ROOT="./MergedModel/finalists/${TAG}"
  FINAL_DIR="${OUTPUT_ROOT}/arm-svd"

  echo "========== Candidate ${TAG} =========="
  echo "svd_max_rank=${SVD_MAX_RANK} subspace_sim_threshold=${SUBSPACE_SIM_THRESHOLD}"
  echo "output_dir=${FINAL_DIR}"

  if [[ -f "${FINAL_DIR}/config.json" ]]; then
    echo "[Build] Reusing existing merged checkpoint at ${FINAL_DIR}"
  else
    python -u ram-main.py \
      --base_model "${BASE_MODEL}" \
      --task_models "${TASK_MODELS[@]}" \
      --merge_mode arm-svd \
      --skip_overlap_stats \
      --svd_energy 0.95 \
      --svd_max_rank "${SVD_MAX_RANK}" \
      --subspace_sim_threshold "${SUBSPACE_SIM_THRESHOLD}" \
      --private_scale 0.5 \
      --output_dir "${OUTPUT_ROOT}"
  fi

  DIAG_PATH="${FINAL_DIR}/arm-svd_diagnostics.json"
  if [[ -f "${DIAG_PATH}" ]]; then
    python - <<'PY' "${DIAG_PATH}" "${TAG}" "${FINAL_DIR}"
import json
import os
import sys

diag_path = sys.argv[1]
tag = sys.argv[2]
final_dir = sys.argv[3]

with open(diag_path, "r", encoding="utf-8") as handle:
    payload = json.load(handle)

stats = payload["global"]
size_bytes = 0
for root, _, files in os.walk(final_dir):
    for name in files:
        size_bytes += os.path.getsize(os.path.join(root, name))

size_gib = size_bytes / (1024 ** 3)
print(
    f"[BuildSummary] {tag}: "
    f"shared_clusters={stats.get('shared_clusters', 0)}, "
    f"shared_atoms={stats.get('shared_atoms', 0)}, "
    f"raw_threshold_pairs={stats.get('raw_threshold_pairs', 0)}/{stats.get('raw_cross_agent_pairs', 0)}, "
    f"raw_max_abs_similarity={stats.get('raw_max_abs_similarity', 0.0):.4f}, "
    f"shared_private_norm_ratio={stats.get('shared_private_norm_ratio', 0.0):.4f}, "
    f"size_gib={size_gib:.2f}"
)
PY
  else
    echo "[BuildSummary] ${TAG}: diagnostics file not found at ${DIAG_PATH}"
  fi

  echo "========== Finished ${TAG} =========="
  echo
done

echo "========== Full ARM-SVD Build Finished =========="
