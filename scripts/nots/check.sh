#!/bin/bash
# Run on the NOTS login node. Checks, from a short debug job on a compute node, what a Claude session there needs:
# outbound HTTPS, and git / tmux / claude (system or $WORK_sizhe/envs/tools). Takes about a minute.
set -uo pipefail
srun --partition=debug --ntasks=1 --time=00:05:00 bash -lc '
echo "node: $(hostname)"
for url in https://api.anthropic.com https://claude.ai https://github.com https://huggingface.co; do
  code=$(curl -sS -m 10 -o /dev/null -w "%{http_code}" "$url" 2>&1) && echo "ok   $url (HTTP $code)" || echo "FAIL $url: $code"
done
export PATH="$HOME/.local/bin:$PATH:$WORK_sizhe/envs/tools/bin"
for t in git tmux rg claude; do command -v $t >/dev/null && echo "ok   $t: $(command -v $t)" || echo "MISSING $t"; done
'
