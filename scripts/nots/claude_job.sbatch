#!/bin/bash -l
# Claude Code in a detached tmux session on a compute node, inside the conda env $WORK_sizhe/envs/beat2body
# (which also provides git and tmux). Submit from the repo root; commands are in docs/NOTS.md.
module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate "$WORK_sizhe/envs/beat2body"
export PATH="$HOME/.local/bin:$PATH" HF_HOME="$WORK_sizhe/hf_cache"
tmux -L "claude-$SLURM_JOB_ID" new-session -d -s claude -c "$SLURM_SUBMIT_DIR" "claude; exec bash"
echo "$(date) node $(hostname) job $SLURM_JOB_ID"
while tmux -L "claude-$SLURM_JOB_ID" has-session -t claude 2>/dev/null; do sleep 60; done
