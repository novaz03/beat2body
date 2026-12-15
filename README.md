# Beat2Body: music- and genre-conditioned 2D dance generation

Beat2Body takes a music clip and one of ten dance genres and generates a 2D stick-figure dancer (17 COCO joints,
30 fps). It learns from ordinary single-camera video rather than motion capture: 1,410 front-camera videos of the
[AIST Dance Video Database](https://aistdancedb.ongaaccel.jp/), turned into skeletons with DWPose. The model is the
EDGE diffusion transformer adapted to 2D, with added losses for body size, movement energy, foot contact and jump
gravity.

YinHsuan Hsu, Yi Xin and Sizhe Zhang. ELEC/COMP 576 (Introduction to Deep Learning), Rice University, Fall 2026.

**Final report:** [reports/paper/beat2body_report.pdf](reports/paper/beat2body_report.pdf)
([LaTeX source](reports/paper/beat2body_report.tex)).
**Poster:** [reports/poster/](reports/poster/beat2body_poster.tex). **Proposal:** [reports/ieee-proposal/](reports/ieee-proposal/Beat2Body_Proposal.pdf).

## Results

Base model 6.1 on the ten held-out test songs (769 windows of 5 s). "Real" is real training dances of the same
genres scored against the real test dances: the floor no model should beat.

| | Real | First model (A) | EDGE in 2D | **6.1** |
|---|---:|---:|---:|---:|
| Kinetic FID (FID_k) ↓ | 3.5 | 43.7 | 25.0 | **17.2** |
| Pose FID (FID_p) ↓ | 6.9 | 34.6 | 15.6 | 20.6 |
| Planted-foot sliding (torso lengths) | 0.022 | – | – | 0.049 |
| Jump fall rate (torso lengths / frame²) | 0.0194 | – | – | **0.0194** |
| Speed (1 = real test dances) | 0.97 | 0.52 | 0.72 | 1.19 |

Generated jumps fall at real gravity, but the feet slide twice as much as real dancers' and the dancer moves too
much. Probes that stretch or shift the music show that the model dances in the *style* of the music but ignores its
tempo and beat; sampling-time tempo guidance moves the dance toward the song's tempo without retraining. Details,
failed experiments and limitations are in the report; every training run is listed in [docs/MODELS.md](docs/MODELS.md).

## Setup

```bash
conda create -n beat2body python=3.11 -y && conda activate beat2body
pip install -e ".[train,audio,dev]"    # torch, librosa, pytest, ruff
python -m beat2body --help             # every step is a subcommand
```

Videos (pose extraction, rendering) also need `ffmpeg` on the PATH. Pose extraction has its own extras
(`.[dwpose]`, `.[openpose]`, `.[mediapipe]`), and launching SageMaker jobs needs `.[aws]`.

## Data

The processed data is public on Hugging Face, one dataset per pose tool, in the same layout as `2d/`:

| Dataset | Pose tool |
|---|---|
| [`SizheZ03/AISTDance_dwpose`](https://huggingface.co/datasets/SizheZ03/AISTDance_dwpose) | DWPose (used for training) |
| [`SizheZ03/AISTDance_openpose`](https://huggingface.co/datasets/SizheZ03/AISTDance_openpose) | OpenPose |
| [`SizheZ03/AISTDance_mediapipe`](https://huggingface.co/datasets/SizheZ03/AISTDance_mediapipe) | MediaPipe |

```bash
python -m beat2body hf download --tool dwpose    # keypoints, music features, clips and split into 2d/
python -m beat2body data --tool dwpose           # check the PyTorch loader
```

Split: train / validation by video (1,013 / 161 videos); **one song per genre is held out as the test set**
(236 videos). The AIST videos are free for academic research only and must be cited (Tsuchida et al., ISMIR 2019);
see the [terms of use](https://aistdancedb.ongaaccel.jp/terms_of_use/). To rebuild the data from the videos, see
[docs/pipeline_2d.md](docs/pipeline_2d.md).

## Reproducing the report

Train the base model 6.1 (46.9M parameters, 30k steps; about 2 hours on one L4 GPU). These flags reproduce 6.1's
recorded configuration exactly:

```bash
python -m beat2body train --out runs/v61 --amp \
    --recipe edge --schedule cosine --warmup 1000 --grad-clip 1 --select val_loss --steps 30000 --sample-every 2000 \
    --scale-norm dancer --d-model 512 --ff 1024 --layers 8 --heads 8 \
    --bone-weight 1 --energy-weight 0.25 \
    --foot-contact label-prev --foot-weight 50 --root-accel-weight 5 --foot-max-t 500 \
    --gravity-weight 0.1 --gravity-down-weight 10 --gravity-max-t 500
```

The other runs differ from their parent by the flags in [docs/MODELS.md](docs/MODELS.md) ("Design options" and
"All runs"). Then:

```bash
R=runs/v61
# realism, physics and energy on the test songs (Tables I-II)
python -m beat2body evaluate --checkpoint $R/model.pt --split test --subset all --seed 0 --steps 50 --eta 1 \
    --guidance 2 --batch-size 64 --long-seconds 20 --tag feet2_raw_genre
# does the dance follow the music? (Table III)
python -m beat2body music-fit scorer                                   # once
python -m beat2body music-fit evaluate --checkpoint $R/model.pt
python -m beat2body probe tempo-stretch --checkpoint $R/model.pt
python -m beat2body probe beat-shift --checkpoint $R/model.pt
# sampling-time tempo guidance (Sec. IV-C)
python -m beat2body tempo-critic --out runs/tempo_critic/critic.pt     # 13 parameters, CPU
python -m beat2body music-fit evaluate --checkpoint $R/model.pt --tempo-guide 0.1 --tag tg0.1
python -m beat2body evaluate --checkpoint $R/model.pt --split test --tempo-guide 0.1 --tag tg0.1
# 20 s videos: real dancer next to the generated dance, with the music
python -m beat2body report $R --split test
```

Figures: `python reports/poster/make_figures.py` (Figs. 1, 3, 4), `reports/poster/figures/architecture.tex`
(Fig. 2, TikZ), `python scripts/collect_report.py build` (Fig. 5) and
`python reports/2026-12-06_tempo_guide/plot_legs.py` (Fig. 6). The report builds with
`cd reports/paper && latexmk -pdf beat2body_report.tex`.

## Where each part of the report is in the code

| Report | Code |
|---|---|
| Data: pose extraction, cleaning, normalization, music features, split (Sec. III) | [`beat2body/pose/`](beat2body/pose/), [`beat2body/prep/`](beat2body/prep/), [`beat2body/skeleton.py`](beat2body/skeleton.py), [`beat2body/aist.py`](beat2body/aist.py), [`beat2body/data.py`](beat2body/data.py) |
| Network: transformer decoder, music encoder, FiLM, contact head (Sec. IV-A) | [`beat2body/model/edge.py`](beat2body/model/edge.py), [`beat2body/model/nets.py`](beat2body/model/nets.py) |
| Diffusion, guidance, sampling, EDGE + bone + energy + foot losses (Sec. IV-A, IV-B) | [`beat2body/model/diffusion.py`](beat2body/model/diffusion.py) |
| Gravity loss, jump detection, physics measures (Sec. IV-B, V-A) | [`beat2body/physics.py`](beat2body/physics.py) |
| Training, optimizer, checkpoint selection | [`beat2body/train.py`](beat2body/train.py), [`beat2body/model/adan.py`](beat2body/model/adan.py) |
| Tempo critic and sampling-time tempo guidance (Sec. IV-C) | [`beat2body/tempo_guide.py`](beat2body/tempo_guide.py) |
| FID_k / FID_p, diversity, BAS, speed, BeatPow, BoneCV (Sec. V-A) | [`beat2body/evaluate.py`](beat2body/evaluate.py) |
| Music dependence: tempo accuracy, beat lock, song / moment matching; tempo-stretch and beat-shift probes | [`beat2body/music_fit.py`](beat2body/music_fit.py), [`beat2body/probe.py`](beat2body/probe.py) |
| Beat condition with a beat-alignment loss (run 8.1) | [`beat2body/beat_estimator.py`](beat2body/beat_estimator.py), `--beat-*` options of `train` |
| Hard foot lock and soft foot lock (Stage D) | [`beat2body/model/footlock.py`](beat2body/model/footlock.py) |
| Style condition (run 5.1) | [`beat2body/model/style.py`](beat2body/model/style.py) |
| Videos and stick figures | [`beat2body/report.py`](beat2body/report.py), [`beat2body/render.py`](beat2body/render.py), [`beat2body/video.py`](beat2body/video.py) |
| Compute: AWS SageMaker, Rice NOTS (Slurm), Colab | [`beat2body/aws.py`](beat2body/aws.py), [`scripts/nots/`](scripts/nots/), [`scripts/colab_train.py`](scripts/colab_train.py), [`scripts/colab_eval.py`](scripts/colab_eval.py) |

## Repository layout

```text
.
├── beat2body/          # Python package; every step is `python -m beat2body <command>`
│   ├── cli.py          # command line
│   ├── model/          # EDGE-style diffusion transformer, losses, Adan, foot lock, style condition, GRU baseline
│   ├── pose/  prep/    # pose tools; cleaning, audio features, clips and split, Hugging Face upload / download
│   └── *.py            # data, training, evaluation, physics, music fit, probes, tempo guidance, reports
├── tests/              # pytest
├── scripts/            # Colab, NOTS (Slurm) and report-building scripts
├── docs/               # MODELS.md (every run), pipeline_2d.md (data), TEAM.md, NOTS.md, colab.md, history/
├── notebooks/          # the team's Colab notebook for queued evaluations
├── reports/            # dated result reports, the poster, the proposal and the final paper
└── 2d/                 # data root (generated data is not tracked; download it from Hugging Face)
```

The reports are dated and each has a README with its numbers; the summary of all runs up to the poster is
[reports/2026-12-01_report/](reports/2026-12-01_report/README.md), and the music-following experiments are in
[2026-12-05_music_fit](reports/2026-12-05_music_fit/), [2026-12-06_beat_it](reports/2026-12-06_beat_it/README.md)
and [2026-12-06_tempo_guide](reports/2026-12-06_tempo_guide/README.md).

## Development

Code goes in the package as modules with a CLI entry point, not in notebooks. Run `ruff check beat2body` and
`pytest` before committing.
