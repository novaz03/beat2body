# beat2body on Rice NOTS

## Setup, from the rice-research project

| Item | Value |
|---|---|
| Login | `ssh <netid>@nots.rice.edu`, from the Rice network or the VPN |
| Shell | bash. `~/.bash_profile` must source `~/.bashrc`, which exports `WORK_sizhe` |
| Work space | `$WORK_sizhe=/storage/hpc/work/ivhicks/sizhe` (2 TB per group, not purged). `$HOME` has only 10 GB |
| Repo | `$WORK_sizhe/beat2body`, cloned over SSH with a key added to GitHub |
| Conda | `module load Miniforge3 && eval "$(conda shell.bash hook)"`. Use the hook, not `conda init` |
| Environment | `$WORK_sizhe/envs/beat2body` (conda; also provides git and tmux for jobs) |
| GPU | `--partition=commons --gres=gpu:1` gives an NVIDIA L40S (48 GB). The driver is 535, so CUDA 12.2 at most; the environment uses PyTorch built for CUDA 12.1 |
| Hugging Face cache | `HF_HOME=$WORK_sizhe/hf_cache`. Download on the login node; run jobs with `HF_HUB_OFFLINE=1` |
| Internet | Login and compute nodes have it (checked 2026-12-04). Still do large downloads (data, models, pip) on the login node |
| Limits | commons: 24 h; long: 72 h; debug: 30 min. Check with `sinfo -s` |

## Claude Code on a compute node

Claude runs in tmux inside a Slurm job. The login node only submits the job and attaches to it. Compute nodes reach
api.anthropic.com, GitHub and Hugging Face, but have no git or tmux of their own (checked 2026-12-04), so both come
from the conda environment.

### Once, on the login node

`$HOME` has a 10 GB quota, so caches, environments and Claude Code all live in `$WORK_sizhe`:

```bash
cat >> ~/.bashrc <<'RC'
export CONDA_PKGS_DIRS=$WORK_sizhe/conda/pkgs
export PIP_CACHE_DIR=$WORK_sizhe/cache/pip
export XDG_CACHE_HOME=$WORK_sizhe/cache
export HF_HOME=$WORK_sizhe/hf_cache
export CLAUDE_CONFIG_DIR=$WORK_sizhe/claude/config
export PATH=$HOME/.local/bin:$PATH
RC
source ~/.bashrc
rm -rf ~/.conda/pkgs ~/.cache/pip            # caches from the failed attempt, if any
mkdir -p $WORK_sizhe/claude/share ~/.local/share && ln -sfn $WORK_sizhe/claude/share ~/.local/share/claude

# conda environment: Python, git, tmux, ripgrep; PyTorch for CUDA 12.1 (driver 535 allows at most 12.2)
module load Miniforge3 && eval "$(conda shell.bash hook)"
conda create -y -p $WORK_sizhe/envs/beat2body -c conda-forge --override-channels python=3.11 git tmux ripgrep
conda activate $WORK_sizhe/envs/beat2body
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
cd $WORK_sizhe/beat2body && pip install -e ".[train,data,audio,dev]"

# Claude Code: binary in $WORK_sizhe/claude/share (via the link), launcher in ~/.local/bin
curl -fsSL https://claude.ai/install.sh | bash
mkdir -p logs/nots
quota -s                                     # home usage should be small
```

### Each session

Start tmux on the login node, then an interactive job inside it. The login-node tmux keeps the job's terminal alive
when you disconnect.

```bash
tmux new -s claude                    # on the login node; note which one (e.g. loginx2)
srun -p commons -c 4 --mem=16G -t 08:00:00 -J claude --pty bash -l
# now on the compute node:
module load Miniforge3 && eval "$(conda shell.bash hook)" && conda activate $WORK_sizhe/envs/beat2body
cd $WORK_sizhe/beat2body && claude
```

- **First time:** Claude asks you to sign in. Open the URL on your Mac and paste the code back. It is saved in
  `$CLAUDE_CONFIG_DIR`.
- **Disconnect / reconnect:** `Ctrl-b d`, or just close the laptop. Later: `ssh <netid>@nots.rice.edu`, then
  `ssh loginx2` (the same login node), then `tmux attach -t claude`.
- **Job ends** when you leave the shell or at `-t`. Then start a new `srun` and run `claude --continue`.
- **Options:** `-t 24:00:00` (commons maximum), `-p long -t 72:00:00`, `-c 16 --mem=64G`, `--gres=gpu:1`. Prefer
  submitting training as its own batch job over a GPU in the Claude job.
- **Alternative without a login-node tmux:** `scripts/nots/claude_job.sbatch` runs tmux on the compute node itself
  (submit with `sbatch -J claude ...`, attach with `srun --jobid=<job> --overlap --pty <env>/bin/tmux -L claude-<job>
  attach -t claude`). It survives a login-node reboot.

## Training and evaluation jobs

Data and checkpoints are downloaded once on the login node (the private runs repo needs `hf auth login`; the token
is stored under `$HF_HOME` in `$WORK_sizhe`). Jobs run offline.

```bash
cd $WORK_sizhe/beat2body && conda activate $WORK_sizhe/envs/beat2body
hf auth login
python -m beat2body hf download --tool dwpose --parts keypoints features meta            # data -> 2d/
hf download SizheZ03/beat2body-runs --include "2d/features/contact/*" --local-dir .       # heel / toe labels
hf download SizheZ03/beat2body-runs runs/<job>/model.pt --local-dir .                     # a checkpoint
```

| Job | Command (from the repo root) | Output |
|---|---|---|
| Train | `sbatch -J <name> scripts/nots/train.sbatch <train options>` | `runs/<name>/`; resubmit the same `-J` to resume |
| Evaluate | `sbatch -J ev-<name> scripts/nots/eval.sbatch runs/<run>/model.pt <tag> [options]` | `runs/<run>/eval_test_<tag>.json`, `.log` |
| Watch | `squeue --me`; `tail -f logs/nots/<name>-<jobid>.out` | |

Results go to the Hugging Face runs repo as before: `hf upload SizheZ03/beat2body-runs runs/<run> runs/<run>`.

## Working rules

- Training and evaluation run as Slurm batch jobs, with logs under `logs/`. They do not run inside the Claude session
  or on the login node.
- Downloads happen on the login node. Jobs set `HF_HUB_OFFLINE=1` and read from `$HF_HOME`.
- Data, checkpoints and caches stay in `$WORK_sizhe` (or `/scratch/$USER`, purged after 14 days), never in git.
  Small result files (JSON, CSV) go to git; checkpoints and videos go to the Hugging Face runs repo, as before.
- Never reinstall packages in the environment while jobs that use it are running.
- No tokens in files. Hugging Face and GitHub credentials are set up once on NOTS by you (`hf auth login`, SSH key).
