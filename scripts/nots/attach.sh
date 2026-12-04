#!/bin/bash
# Run on the login node: opens the Claude tmux session of a running job (default: your newest running "claude" job).
# It joins the job as an extra step (srun --overlap), so no ssh to the compute node is needed.
# Detach with Ctrl-b d: the job and Claude keep running. To end the job: type exit in the tmux shell, or scancel <job>.
set -euo pipefail
job="${1:-$(squeue -u "$USER" -n claude -t RUNNING -h -o %i | sort -n | tail -1)}"
[ -n "$job" ] || { echo "no running claude job; start one with scripts/nots/start.sh"; exit 1; }
exec srun --jobid="$job" --overlap --ntasks=1 --pty "$WORK_sizhe/envs/tools/bin/tmux" -L "claude-$job" attach -t claude
