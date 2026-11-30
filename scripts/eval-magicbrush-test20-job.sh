#!/bin/bash
#SBATCH --job-name=ip2p-test20
#SBATCH --account=mds_team
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm-%j.out

set -e
cd "$SLURM_SUBMIT_DIR"

project_scratch="/scratch/mds_team_root/mds_team/$USER/Fall26ImageEditor"
export MDST_OUTPUT_ROOT="$project_scratch"
export HF_HOME="$project_scratch/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

module load python
source pytorch_tutorial/bin/activate
python -c "import torch; assert torch.cuda.is_available()"
python -u eval_magicbrush_test20.py \
    --config configs/baseline-general256-300k.yaml \
    --eval-config configs/general256-magicbrush-test20.yaml
