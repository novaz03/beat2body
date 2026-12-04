#!/bin/bash -l
# Batch job body (submitted by start.sh): a detached tmux session running Claude Code in the repo, kept alive until the
# session is closed or the time limit is reached. History stays in ~/.claude, so `claude --continue` resumes it in the
# next job. git and tmux come from $WORK_sizhe/envs/tools (scripts/nots/tools.sh); compute nodes lack them.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH:$WORK_sizhe/envs/tools/bin"
command -v tmux >/dev/null || { echo "tmux not found: run scripts/nots/tools.sh on the login node"; exit 1; }
command -v claude >/dev/null || { echo "claude not found: run scripts/nots/install.sh on the login node"; exit 1; }
SOCK="claude-$SLURM_JOB_ID"
tmux -L "$SOCK" new-session -d -s claude -c "$SLURM_SUBMIT_DIR" "claude; exec bash -l"
echo "$(date) node $(hostname) job $SLURM_JOB_ID: attach with scripts/nots/attach.sh $SLURM_JOB_ID"
while tmux -L "$SOCK" has-session -t claude 2>/dev/null; do sleep 60; done
echo "$(date) tmux session closed; job ends"
