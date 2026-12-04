#!/bin/bash -l
#SBATCH -p commons
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/nots/%x-%j.out
# Train one model on an L40S. From the repo root:
#   sbatch -J v64 scripts/nots/train.sbatch <beat2body train options>
# Output: runs/<job name>/ (model.pt, metrics.jsonl, samples/). Resumable: submitting again with the same -J
# continues from runs/<job name>/ckpt/last.pt.
module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate "$WORK_sizhe/envs/beat2body"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
OUT="runs/$SLURM_JOB_NAME"
echo "$(date) $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) commit $(git rev-parse --short HEAD)"
python -m beat2body train --out "$OUT" --checkpoint-dir "$OUT/ckpt" --device cuda --amp "$@"
