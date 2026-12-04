# Claude Code on NOTS (Rice), on a compute node

The login node only submits jobs and attaches to them. Claude Code and everything it runs live inside a Slurm job on
a compute node. The session runs in tmux, so closing your laptop does not end it; only the job's time limit does.

```
Mac ──ssh──▶ nots.rice.edu (login: sbatch, attach) ──srun --overlap──▶ compute node: tmux ─ claude (in the repo)
```

## Once

1. **Connect.** From off campus, turn on the Rice VPN first. Then `ssh <netid>@nots.rice.edu`.
2. **Clone the repo** into `$HOME`. `$HOME` has 10 GB and is not purged; put large data in `$WORK` or `/scratch/$USER`,
   where files are purged after 14 days.
   ```
   git clone https://github.com/novaz03/beat2body.git && cd beat2body && git switch nots/claude-session
   ```
3. **Check the compute nodes:** `scripts/nots/check.sh`. This runs a 5-minute debug job. It must print `ok` for
   `api.anthropic.com` and `claude.ai`. If those fail, the nodes have no outbound internet and Claude can't run there:
   ask CRC whether a proxy exists. Also check that it finds `tmux`.
4. **Install Claude Code:** `scripts/nots/install.sh`. This puts the binary in `~/.local/bin`; no Node.js is needed.

## Each session

```
cd ~/beat2body
scripts/nots/start.sh                      # commons partition, 8 h, 4 CPUs, 16 GB
scripts/nots/attach.sh                     # opens the session
```

- **First time only:** Claude asks you to sign in. Open the printed URL on your Mac, approve, and paste the code back.
  The sign-in is saved in `~/.claude` and reused by later jobs.
- **Detach:** press `Ctrl-b` then `d`. Claude keeps working. Run `attach.sh` again from any login.
- **Resume after the job ends:** start a new job, then run `claude --continue` in it.
- **End the session:** run `/exit` in Claude, then `exit` in the shell. Or run `scancel <job>`.

| Need | Option |
|---|---|
| Longer than 8 h | `start.sh --time=24:00:00` (commons limit), or `--partition=long --time=72:00:00` |
| More CPU or memory | `start.sh --cpus-per-task=16 --mem=64G` |
| A GPU | Unconfirmed on the new NOTS: check `sinfo -o "%P %G"`, then add `--gres=gpu:1` and the GPU partition |
| See the queue | `squeue -u $USER` |

## Rules this follows

- Login nodes are only for light work; CRC can revoke access for heavy work there. Here they only run `ssh`, `sbatch`,
  `srun` and tmux attach.
- Claude's commands (tests, scripts, `pip`) run inside the job's allocation on the compute node.
- No tokens in files. To push to GitHub from NOTS, set up an SSH key or `gh auth login` on NOTS yourself.
