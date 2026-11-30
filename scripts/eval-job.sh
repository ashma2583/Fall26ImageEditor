#!/bin/bash
#SBATCH --job-name=ip2p-eval
#SBATCH --account=mds_team
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/slurm-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

# Read checkpoints from, and cache models in, the same scratch storage that
# train-job.sh writes to. Results stay small and go to outputs/eval in the repo.
project_scratch="/scratch/mds_team_root/mds_team/$USER/Fall26ImageEditor"
export MDST_OUTPUT_ROOT="$project_scratch"
export HF_HOME="$project_scratch/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
mkdir -p "$HF_HOME" outputs

module load python
source pytorch_tutorial/bin/activate

# Verify GPU
nvidia-smi
python -c "import torch; assert torch.cuda.is_available()"

# Evaluate, e.g. sbatch scripts/eval-job.sh --config configs/continuous.yaml
python -u evaluate.py "$@"
