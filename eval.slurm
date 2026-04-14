#!/bin/bash
#SBATCH -J RAM-EVAL
#SBATCH -o /data2/group_王翔/xjh/projects/mrl/logs/EVAL_%j.out
#SBATCH -e /data2/group_王翔/xjh/projects/mrl/logs/EVAL_%j.err
#SBATCH -p RTX4090
#SBATCH --qos=normal
#SBATCH --chdir=/data2/group_王翔/xjh/projects/mrl
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH -t 2-00:00:00

set -u

PROJECT_ROOT=/data2/group_王翔/xjh/projects/mrl
cd "${PROJECT_ROOT}"

RUN_CURE="${RUN_CURE:-1}"
RUN_MEMAGENT="${RUN_MEMAGENT:-1}"
RUN_TOOLUSE="${RUN_TOOLUSE:-1}"
STRICT_EVAL="${STRICT_EVAL:-0}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

run_stage() {
  local stage_name="$1"
  local script_path="$2"

  if [[ ! -f "${script_path}" ]]; then
    log "[${stage_name}] script not found: ${script_path}"
    if [[ "${STRICT_EVAL}" == "1" ]]; then
      exit 1
    fi
    return 0
  fi

  log "[${stage_name}] start"
  if bash "${script_path}"; then
    log "[${stage_name}] done"
    return 0
  fi

  log "[${stage_name}] failed"
  if [[ "${STRICT_EVAL}" == "1" ]]; then
    exit 1
  fi
  return 0
}

if [[ "${RUN_CURE}" == "1" ]]; then
  run_stage "CURE" "${PROJECT_ROOT}/eval_cure.slurm"
else
  log "[CURE] skipped (RUN_CURE=${RUN_CURE})"
fi

if [[ "${RUN_MEMAGENT}" == "1" ]]; then
  run_stage "MemAgent" "${PROJECT_ROOT}/eval_memagent.slurm"
else
  log "[MemAgent] skipped (RUN_MEMAGENT=${RUN_MEMAGENT})"
fi

if [[ "${RUN_TOOLUSE}" == "1" ]]; then
  run_stage "ToolUse" "${PROJECT_ROOT}/eval_tooluse.slurm"
else
  log "[ToolUse] skipped (RUN_TOOLUSE=${RUN_TOOLUSE})"
fi

log "Evaluation pipeline finished."
