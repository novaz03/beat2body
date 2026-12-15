#!/bin/bash -l
#SBATCH -p commons
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o logs/nots/%x-%j.out
# Test-set evaluation with the standard protocol (seed 0, DDIM 50, eta 1, guidance 2, 20 s long dances; the
# real reference is genre-matched). From the repo root:
#   sbatch -J ev-v64 scripts/nots/eval.sbatch runs/<run>/model.pt <tag> [more evaluate options]
# Writes runs/<run>/eval_test_<tag>.json and .log next to the checkpoint.
module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate "$WORK_sizhe/envs/beat2body"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
CK="$1"; TAG="$2"; shift 2
echo "$(date) $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) commit $(git rev-parse --short HEAD)"
python -m beat2body evaluate --checkpoint "$CK" --tag "$TAG" --split test --subset all --seed 0 --steps 50 --eta 1 \
    --guidance 2 --batch-size 64 --long-seconds 20 --device cuda "$@" 2>&1 | tee "$(dirname "$CK")/eval_test_$TAG.log"
exit "${PIPESTATUS[0]}"
