#!/usr/bin/env bash
#SBATCH --job-name=chess-pool-xl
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
[[ $# == 2 && "$1" == /* && "$2" == /* && -f "$1" && -x "$2" ]] || exit 2
: "${SLURM_JOB_ID:?Requires an approved allocation}"
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]] || exit 2
pool="$1"
study_python="$2"
source_root="$("$study_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$pool")"
export PYTHONPATH="$source_root/rl" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT RAY_ADDRESS
exec "$study_python" -m gradient_launch.worker --pool "$pool" --gpus 4
