#!/bin/bash
# Run once on the NOTS login node (it downloads packages; jobs have no reliable internet).
# Creates the conda environment $WORK_sizhe/envs/beat2body with PyTorch for CUDA 12.1: the L40S nodes run driver 535,
# which supports CUDA 12.2 at most, so the default (newer CUDA) PyTorch wheels would not see the GPU.
# Never rerun this while jobs that use the environment are running.
set -euo pipefail
: "${WORK_sizhe:?export WORK_sizhe in ~/.bashrc first}"
ENV="$WORK_sizhe/envs/beat2body"
module load Miniforge3
eval "$(conda shell.bash hook)"
[ -d "$ENV" ] || conda create -y -p "$ENV" python=3.11
conda activate "$ENV"
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
cd "$(dirname "$0")/../.."
pip install -e ".[train,data,audio,dev]"
python -c "import torch, beat2body; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
