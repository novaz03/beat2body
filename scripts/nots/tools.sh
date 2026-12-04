#!/bin/bash
# Run once on the NOTS login node. Compute nodes have no git or tmux, so this puts them (with ripgrep, which Claude
# Code uses for search) in a small conda environment, $WORK_sizhe/envs/tools. The Claude job appends its bin/ to PATH,
# so system programs still win where they exist.
set -euo pipefail
: "${WORK_sizhe:?export WORK_sizhe in ~/.bashrc first}"
module load Miniforge3
eval "$(conda shell.bash hook)"
conda create -y -p "$WORK_sizhe/envs/tools" -c conda-forge --override-channels git tmux ripgrep
"$WORK_sizhe/envs/tools/bin/tmux" -V && "$WORK_sizhe/envs/tools/bin/git" --version
