#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --partition=<your-partition>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
# Run any script of this repo as a single-GPU Slurm job, e.g.
#   sbatch scripts/slurm/run.sbatch scripts/4_rl_attack/two_agent.sh
#   sbatch scripts/slurm/run.sbatch scripts/eval/run_eval.sh mixture repair_rl_attack
# Edit the #SBATCH lines above for your cluster (or pass --account/--partition to sbatch).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
bash "$@"
