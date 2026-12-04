# beat2body on Rice NOTS

## Setup, from the rice-research project

| Item | Value |
|---|---|
| Login | `ssh <netid>@nots.rice.edu`, from the Rice network or the VPN |
| Shell | bash. `~/.bash_profile` must source `~/.bashrc`, which exports `WORK_sizhe` |
| Work space | `$WORK_sizhe=/storage/hpc/work/ivhicks/sizhe` (2 TB per group, not purged). `$HOME` has only 10 GB |
| Repo | `$WORK_sizhe/beat2body`, cloned over SSH with a key added to GitHub |
| Conda | `module load Miniforge3 && eval "$(conda shell.bash hook)"`. Use the hook, not `conda init` |
| Environment | `$WORK_sizhe/envs/beat2body`, built by `scripts/nots/env.sh` |
| GPU | `--partition=commons --gres=gpu:1` gives an NVIDIA L40S (48 GB). The driver is 535, so CUDA 12.2 at most; the environment uses PyTorch built for CUDA 12.1 |
| Hugging Face cache | `HF_HOME=$WORK_sizhe/hf_cache`. Download on the login node; run jobs with `HF_HUB_OFFLINE=1` |
| Internet | Login and compute nodes have it (checked 2026-12-04). Still do large downloads (data, models, pip) on the login node |
| Limits | commons: 24 h; long: 72 h; debug: 30 min. Check with `sinfo -s` |

## Claude Code on a compute node

Claude runs inside a Slurm job, in tmux. The login node only submits the job and attaches to it.

```
Mac ──ssh──▶ nots.rice.edu (login: sbatch, attach) ──srun --overlap──▶ compute node: tmux ─ claude (in the repo)
```

### Once

```
cd $WORK_sizhe && git clone git@github.com:novaz03/beat2body.git && cd beat2body
git switch nots/claude-session
scripts/nots/check.sh      # 5-min debug job: can a compute node reach api.anthropic.com and claude.ai? is tmux there?
scripts/nots/tools.sh      # git, tmux, ripgrep into $WORK_sizhe/envs/tools (compute nodes have no git or tmux)
scripts/nots/install.sh    # Claude Code binary into ~/.local/bin (no Node.js needed)
scripts/nots/env.sh        # conda environment with CUDA-12.1 PyTorch (downloads; login node)
```

Checked on 2026-12-04 (node bb7u11g1): compute nodes reach api.anthropic.com, claude.ai, GitHub and Hugging Face
with no proxy, but have no `git` or `tmux`. `tools.sh` provides both. Run `check.sh` again after the three
scripts above: every line should say `ok`.

If a later check fails:
- **`ok` for both Anthropic addresses:** use the compute-node session below.
- **`FAIL`:** compute nodes have no outbound internet, and Claude Code cannot run on them, because every turn calls
  the Anthropic API. In that case run `claude` in tmux on the login node instead. Claude itself is light (one process,
  mostly waiting on the network); all real work still goes to Slurm jobs (rules below). Or ask CRC whether there is
  a proxy.

### Each session

```
cd $WORK_sizhe/beat2body
scripts/nots/start.sh                      # commons, 8 h, 4 CPUs, 16 GB, no GPU
scripts/nots/attach.sh                     # opens the session
```

- **Sign in, first time only:** open the URL Claude prints on your Mac, approve, and paste the code back. The
  sign-in is saved in `~/.claude` and reused by later jobs.
- **Detach:** `Ctrl-b` then `d`. Claude keeps working. Run `attach.sh` again from any login.
- **Resume after a job ends:** start a new job and run `claude --continue`.
- **End:** `/exit` in Claude, then `exit` in the shell, or `scancel <job>`.

| Need | Option |
|---|---|
| Longer | `start.sh --time=24:00:00`, or `--partition=long --time=72:00:00` |
| More CPU or memory | `start.sh --cpus-per-task=16 --mem=64G` |
| A GPU in the session | `start.sh --gres=gpu:1`. Better: keep the session small and submit training as its own job |
| Queue | `squeue -u $USER` |

## Working rules

- Training and evaluation run as Slurm batch jobs, with logs under `logs/`. They do not run inside the Claude session
  or on the login node.
- Downloads happen on the login node. Jobs set `HF_HUB_OFFLINE=1` and read from `$HF_HOME`.
- Data, checkpoints and caches stay in `$WORK_sizhe` (or `/scratch/$USER`, purged after 14 days), never in git.
  Small result files (JSON, CSV) go to git; checkpoints and videos go to the Hugging Face runs repo, as before.
- Never reinstall packages in the environment while jobs that use it are running.
- No tokens in files. Hugging Face and GitHub credentials are set up once on NOTS by you (`hf auth login`, SSH key).
