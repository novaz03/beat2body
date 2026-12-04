#!/bin/bash
# Run on the login node from the repo root: submits a batch job that runs Claude Code in tmux on a compute node.
#   scripts/nots/start.sh                      # commons, 8 h, 4 CPUs, 16 GB
#   scripts/nots/start.sh --time=24:00:00      # any extra sbatch options override the defaults
#   scripts/nots/start.sh --partition=long --time=72:00:00
# Then attach with scripts/nots/attach.sh. Everything Claude runs (tests, scripts) runs inside this job's allocation.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/nots
sbatch --parsable --job-name=claude --partition=commons --ntasks=1 --cpus-per-task=4 --mem=16G --time=08:00:00 \
  --output=logs/nots/claude-%j.out "$@" scripts/nots/claude_job.sbatch | {
  read -r job
  echo "submitted job $job; waiting for it to start..."
  while [ "$(squeue -j "$job" -h -o %T)" = PENDING ]; do sleep 5; done
  squeue -j "$job" -o "%.10i %.9P %.8T %.10M %.10l %R"
  echo "attach: scripts/nots/attach.sh $job"
}
