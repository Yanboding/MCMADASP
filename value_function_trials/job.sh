#!/bin/bash
# One line of runs.txt per array task. Submit from the repository: mkdir -p value_function_trials/results && sbatch value_function_trials/job.sh
#SBATCH -t 03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH -A def-sarhangi
#SBATCH --array=1-4
#SBATCH --job-name=value_function_trials
#SBATCH --output=/home/dingyanb/projects/def-sarhangi/dingyanb/MCMADASP/value_function_trials/results/line_%a.log

cd /home/dingyanb/projects/def-sarhangi/dingyanb/MCMADASP || exit 1
module load StdEnv/2023 || exit 1
module load scipy-stack/2026a || exit 1
module load gurobi/12.0.0 || exit 1
source ~/env_gurobi/bin/activate || exit 1
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python value_function_trials/train.py $(sed -n "${SLURM_ARRAY_TASK_ID}p" value_function_trials/runs.txt)
