#!/bin/bash
#SBATCH -J SVD-RAM                   # 作业名称
#SBATCH -o /data2/group_王翔/xjh/projects/mrl/logs/SVD_%j.out   # 标准输出文件（%j = 作业ID）
#SBATCH -e /data2/group_王翔/xjh/projects/mrl/logs/SVD_%j.err   # 标准错误文件
#SBATCH -p RTX4090                   # 分区名称（可用 A800 / RTX4090 / L40 / A100）
#SBATCH --qos=normal                 # 服务质量
#SBATCH --chdir=/data2/group_王翔/xjh/projects/mrl
#SBATCH -N 1                         # 申请1个节点
#SBATCH -n 1                         # 申请1个任务（通常1个任务即可）
#SBATCH --cpus-per-task=8            # 每个任务分配xxx个CPU核心（根据需求调整）
#SBATCH --mem=96G                    # 申请xxxGB内存（根据模型大小调整）
#SBATCH -t 1-00:00:00                # 最长运行 1 天

# export VLLM_LOGGING_LEVEL=DEBUG
# export VLLM_TRACE_FUNCTION=1

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 加载所需模块
module load Anaconda3/2025.06

# 激活 AlphaRL 环境（如果你已创建）
source /opt/Software/Anaconda3/etc/profile.d/conda.sh
conda activate /data2/group_王翔/xjh/projects/mrl/.conda/ram-svd

# 切换到项目目录
cd /data2/group_王翔/xjh/projects/mrl   # 请替换为你的实际路径

BASE_MODEL=/backup/group_王翔/xjh/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/
TASK_MODELS=(
  /backup/group_王翔/xjh/huggingface/hub/models--Gen-Verse--ReasonFlux-Coder-7B/
  /backup/group_王翔/xjh/huggingface/hub/models--emrecanacikgoz--Qwen2.5-7B-Instruct-ToolRL-grpo-cold/
  /backup/group_王翔/xjh/huggingface/hub/models--BytedTsinghua-SIA--RL-MemoryAgent-7B/
)

ABLATIONS=(
  "rank8_sim010 8 0.10"
  "rank8_sim050 8 0.05"
  "rank8_sim020 8 0.02"
  "rank4_sim010 4 0.10"
  "rank4_sim050 4 0.05"
  "rank4_sim020 4 0.02"
)

echo "========== Running ARM-SVD Ablations =========="
echo "Base model: ${BASE_MODEL}"
printf 'Task models:\n'
printf '  %s\n' "${TASK_MODELS[@]}"
echo

for entry in "${ABLATIONS[@]}"; do
  read -r TAG SVD_MAX_RANK SUBSPACE_SIM_THRESHOLD <<< "${entry}"
  OUTPUT_ROOT="./MergedModel/ablations/${TAG}"

  echo "========== Running ${TAG} =========="
  echo "svd_max_rank=${SVD_MAX_RANK} subspace_sim_threshold=${SUBSPACE_SIM_THRESHOLD}"

  python -u ram-main.py \
    --base_model "${BASE_MODEL}" \
    --task_models "${TASK_MODELS[@]}" \
    --merge_mode arm-svd \
    --skip_overlap_stats \
    --save_diagnostics_only \
    --svd_max_rank "${SVD_MAX_RANK}" \
    --subspace_sim_threshold "${SUBSPACE_SIM_THRESHOLD}" \
    --output_dir "${OUTPUT_ROOT}"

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
    f"shared_clusters={stats['shared_clusters']}, "
    f"shared_atoms={stats['shared_atoms']}, "
    f"private_atoms={stats['private_atoms']}, "
    f"mean_effective_rank={stats['mean_effective_rank']:.4f}, "
    f"mean_abs_similarity={stats['mean_abs_similarity']:.4f}, "
    f"raw_max_abs_similarity={stats.get('raw_max_abs_similarity', 0.0):.4f}, "
    f"raw_mean_abs_similarity={stats.get('raw_mean_abs_similarity', 0.0):.4f}, "
    f"raw_threshold_pairs={stats.get('raw_threshold_pairs', 0)}/{stats.get('raw_cross_agent_pairs', 0)}"
)
PY
  else
    echo "[AblationSummary] ${TAG}: diagnostics file not found at ${DIAG_PATH}"
  fi

  echo "========== Finished ${TAG} =========="
  echo
done

echo "========== All Ablations Finished =========="
