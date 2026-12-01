#!/bin/bash
#SBATCH --job-name=seed-download
#SBATCH --account=mds_team
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/slurm-%j.out

# Download SEED-Data-Edit Part 3 (multi-turn editing) to team scratch and unpack
# it, and cache MagicBrush, for configs/continuous-seed.yaml. Needs no GPU.

set -e

cd "$SLURM_SUBMIT_DIR"

project_scratch="/scratch/mds_team_root/mds_team/$USER/Fall26ImageEditor"
export HF_HOME="$project_scratch/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
seed_dir="$project_scratch/seed_data_edit"
images_dir="$seed_dir/multi_turn_editing/images"
mkdir -p "$HF_HOME" "$seed_dir" outputs

module load python
source pytorch_tutorial/bin/activate

if [ -f "$images_dir/.extracted" ]; then
    echo "SEED images already unpacked in $images_dir"
else
    # Resumes where it stopped if the job is resubmitted.
    python - "$seed_dir" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="AILab-CVC/SEED-Data-Edit-Part2-3",
    repo_type="dataset",
    allow_patterns=["multi_turn_editing/*"],
    local_dir=sys.argv[1],
)
EOF
    # Join the parts and unpack in one stream, so the 47 GB archive is never written twice.
    cat "$images_dir"/multi_turn.tar.gz.part-* | tar -xzf - -C "$images_dir"
    rm "$images_dir"/multi_turn.tar.gz.part-*
    touch "$images_dir/.extracted"
    echo "Unpacked SEED images into $images_dir"
fi

# Cache MagicBrush (train and test) so training does not spend GPU time downloading it.
python -c "
from data import load_magicbrush
train, test = load_magicbrush(resolution=256, streaming=False, include_original=True)
print(f'MagicBrush cached: {len(train)} train and {len(test)} test turns')
"
du -sh "$seed_dir"
