#!/usr/bin/env bash
#SBATCH --job-name=chess-gradients
#SBATCH --account=ccm
#SBATCH --partition=gpuxl
#SBATCH --qos=gen
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600

set -euo pipefail
[[ $# == 2 ]] || { echo "Usage: run_gpuxl.sh ABS_MANIFEST ABS_PYTHON" >&2; exit 2; }
manifest="$1"
study_python="$2"
[[ "$manifest" == /* && "$study_python" == /* && -f "$manifest" && -x "$study_python" ]] || exit 2
: "${SLURM_JOB_ID:?Submit using sbatch after approving the four-GPU allocation}"
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]] || exit 2
source_root="$("$study_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$manifest")"
export PYTHONPATH="$source_root/rl"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT RAY_ADDRESS
exec "$study_python" -m gradient_study.bundle --manifest "$manifest"
