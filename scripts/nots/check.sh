#!/bin/bash
# Run once on the NOTS login node. Checks, from a short debug job on a compute node, what a Claude session there needs:
# outbound HTTPS to Anthropic, tmux, and git. Takes about a minute (debug partition).
set -uo pipefail
srun --partition=debug --ntasks=1 --time=00:05:00 bash -lc '
echo "node: $(hostname)"
for url in https://api.anthropic.com https://claude.ai https://github.com https://huggingface.co; do
  code=$(curl -sS -m 10 -o /dev/null -w "%{http_code}" "$url" 2>&1) && echo "ok   $url (HTTP $code)" || echo "FAIL $url: $code"
done
echo "proxy: ${https_proxy:-${HTTPS_PROXY:-none}}"
command -v tmux >/dev/null && tmux -V || echo "tmux: not on PATH (try: module avail tmux)"
git --version
'
