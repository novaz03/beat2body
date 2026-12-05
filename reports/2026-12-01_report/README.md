# beat2body: report bundle (2026-12-01)

**Writing the summary? Start with [START_HERE.md](START_HERE.md)**: reading order, the story, which number and
figure supports each claim, and what not to claim.

Everything needed to write up the experiments, in one place: every training run, every test result, the training
logs and job records, figures, and where the checkpoints and videos are. Model descriptions and the lineage of
design decisions are in [docs/MODELS.md](../../docs/MODELS.md). This folder holds the numbers.

Regenerate it with `python scripts/collect_report.py aws && python scripts/collect_report.py build`. No GPU is
needed.

## Headline

Five candidate models were compared on the held-out test songs: 10 songs, one per genre, 769 windows. The
comparison uses the `feet2_raw_genre` protocol: raw output with no foot lock, and as reference the real training
dances of the same genres.

| | FID_k | FID_p | speed / BeatPow | stance drift | jump fall rate | role |
|---|---:|---:|---|---:|---:|---|
| real (train dances vs test) | 3.5 | 6.9 | 0.97 / 0.80 | 0.022 | 0.0194 | reference |
| **6.1** (4.1 + gravity) | 17.2 | 20.6 | 1.19 / 1.41 | 0.049 | 0.0194 | **base model** |
| 6.2 (stage C, foot weight 50) | 18.4 | 27.4 | 1.16 / 1.33 | **0.035** | 0.0200 | best feet; branch for stage D |
| 6.3 (stage C, foot weight 10) | **13.2** | 26.6 | 1.22 / 1.44 | 0.115 | 0.0182 | rejected: feet slide |
| 4.4b | 20.5 | **15.7** | 0.87 / 0.52 | 0.043 | 0.0128 | best poses; low energy, root jitter |
| 4.1 | 23.8 | 24.1 | 1.16 / 1.15 | 0.084 | 0.0119 | previous base |

Ballet jazz and break are the hardest genres. There the models' planted feet slide 3–12× as much as real
dancers' (`figures/genre_ratios.png`).

![test metrics](figures/test_metrics.png)

![per-genre ratios](figures/genre_ratios.png)

![validation loss](figures/val_loss.png)

The validation losses are **not comparable between models**: each model's loss includes its own extra terms
(foot, gravity, contact head). The curves show convergence and where the best step falls. The selected
checkpoint is the lowest validation loss: step 24k for 6.1, see `runs.csv`.

## Files in this folder

| File | Contents |
|---|---|
| `runs.csv` | All 27 kept training runs: label, run folder, SageMaker job, region, GPU, training hours, key settings (size, recipe, scale, bone / energy / foot / root-acceleration / gravity weights), best step, best validation loss, training speed, status. |
| `test_metrics.csv` | One row per evaluated run (21): its newest test evaluation. Columns: FIDs, diversity, beat alignment (BAS), PFC, speed, BeatPow, BoneCV, feet (stance drift, swing speed, no-foot share, root jitter, contact share), physics (jumps, fall rate, floor penetration, drops faster than g), proportion drift over 20 s. `protocol` and `reference` say which evaluation it is (see "Comparability"). |
| `genre_metrics.csv` | The five candidates, per genre, long format: `model, genre, windows, metric, value, real, real_kind`. |
| `contact_head.csv` | Contact-head accuracy, balanced accuracy, Brier score and ECE (6.2, 6.3). It is measured on real windows noised to t=100 (heel / toe / all), and on generated motion against ankle-speed contact. |
| `real_test_reference.json` | The real test dances' values of every measure, as the dashed lines in the figures. |
| `results.json` | The full evaluation JSONs of the five candidates, keyed by label. |
| `aws_jobs.csv` | All 98 SageMaker jobs (us-east-1 and us-west-2): status, GPU, created, training and billable hours, failure reason. |
| `figures/` | `test_metrics.png`, `genre_ratios.png`, `val_loss.png`. |

## Where the rest is (Hugging Face, private: `SizheZ03/beat2body-runs`)

| What | Path |
|---|---|
| Checkpoints | `runs/<job>/model.pt` (selected), `model_best.pt`, `model_last.pt`, `model_raw.pt` (no EMA) |
| Training metrics (config on the first line, then every 100 steps, validation every 2k) | `runs/<job>/metrics.jsonl` |
| Training samples during training | `runs/<job>/samples/*.npz` |
| Evaluation results and logs | `runs/<job>/eval_test_<tag>.json`, `.log` |
| **SageMaker job records and full training logs (CloudWatch)** | `sagemaker/<job>.json`, `sagemaker/<job>.log` |
| Comparison videos 6.1 / 6.2 / 6.3, one per test song, 20 s with music | `reports/2026-11-23_v6/videos/` |
| Earlier videos (2.1b variants, foot fix 4.x, progress GIFs) | `reports/2026-11-19_*/`, `reports/2026-11-20_feet/` |
| Test songs' source videos (audio) | `media/test_videos/` |
| This folder | `reports/2026-12-01_report/` |

The pose data is in the public dataset `SizheZ03/AISTDance_dwpose`. Its pipeline is described in
[docs/pipeline_2d.md](../../docs/pipeline_2d.md).

Earlier analyses, in git under `reports/`:
- `2026-11-19_eval_2x/`: benchmark of the 2.x runs;
- `2026-11-20_feet/`: foot sliding and the foot fix;
- `2026-11-22_physics/`: jumps and gravity;
- `2026-11-22_steps/`;
- `2026-11-24_genres/`: per-genre tables.

## Compute

| | jobs | billable GPU hours |
|---|---:|---:|
| Diffusion training, completed | 30 | 30.1 |
| Diffusion training, stopped | 57 | 5.2 |
| Diffusion training, failed (SciPy `sqrtm(disp=)` in the FID code, 2026-11-19; fixed and resubmitted) | 3 | 0.3 |
| Pose extraction (DWPose, `pose-*` and `sfm-*` shards) | 8 | 4.1 |
| **Total** | **98** | **39.7** |

Single-GPU instances: ml.g6.xlarge (L4), ml.g5.xlarge (A10G) and ml.g6e.xlarge (L40S). A 46.9M model trains
30k steps in about 1.9 h on an L4, and a 7.1M model in about 0.5–0.9 h.

Most stopped jobs are duplicates. Each run was submitted to several instance types and regions at once, to get
capacity, and the extra copies were stopped. 45 of them never started and have empty logs. Three duplicates of
4.5 completed and are not used.

Evaluations ran on Google Colab (L4 / A100) and are not counted here.

## Comparability: read before quoting numbers

- **Protocols.** The five candidates use `feet2_raw_genre`, with genre-matched real reference windows. The
  other runs' newest evaluations are older protocols:
  - `feet2_raw`: same test windows and measures, but the real reference covered only 3 genres;
  - `four_run_full` / first protocol: no feet or physics measures.

  The models' own FIDs are on the same test windows in every protocol and can be compared (about ±1 between
  re-runs). The **real reference rows** cannot: the old ones gave FID 16.5 / 16.5 instead of 3.5 / 6.9.
- **Genres.** Compare FIDs only within a genre. The real reference per genre ranges from 1.9 (pop) to 32.9
  (break), and the windows per genre vary from 53 to 120.
- **Style vs correctness.** How often something happens is style, not an error: the number of jumps, airborne
  share, how often no foot is planted. The correctness measures are per-event:
  - stance drift (sliding while planted);
  - jump fall rate (≈ g = 0.0194);
  - floor penetration;
  - root jitter;
  - proportion drift.
- **2D only.** All measures are on the image. A dancer who turns away from the camera or moves upstage looks
  smaller, which lowers the sliding and jump measures without the motion being better. This matters for 6.3.

## Open questions

- Stage D (soft foot lock using the contact head) on 6.2 / 6.3.
- 4.4b + gravity, with root-acceleration weight about 1: does it keep 4.4b's poses and fix its jitter and
  floaty jumps? This decides between 6.1 and 4.4b as the base.
- On-screen size and facing as a measure, for 6.3's shrinking.
- Video review notes per genre (`reports/2026-11-24_genres/REVIEW.md`, Task C in [docs/TEAM.md](../../docs/TEAM.md)).
