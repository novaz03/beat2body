# Start here: writing the report summary

For whoever writes the summary of the beat2body results (final report, poster or slides). This file covers:
- where to start;
- the story to tell;
- which numbers and figures support each claim, and where to find them;
- what not to claim.

No GPU or code is needed: every number is already in this folder.

## 1. Reading order (about 1 hour)

| # | Read | Time | What you get |
|---|---|---|---|
| 1 | This file | 10 min | The story and the rules |
| 2 | [README.md](README.md) of this folder: headline table, the three figures, "Comparability" | 15 min | The final results and how to read them |
| 3 | [docs/MODELS.md](../../docs/MODELS.md): "Shared by every run", the "All runs" table, "Lineage and what each step taught us" | 20 min | What each model is and why each change was made |
| 4 | One video: `reports/2026-11-23_v6/videos/compare_61_62_63_ballet_jazz_*.mp4` on Hugging Face (`SizheZ03/beat2body-runs`) | 5 min | What the numbers look like (real dancer, then 6.1, 6.2, 6.3; panels flash on beats) |
| 5 | [reports/2026-11-24_genres/README.md](../2026-11-24_genres/README.md) | 10 min | Per-genre tables |

Background, as needed:
- data and model: [docs/pipeline_2d.md](../../docs/pipeline_2d.md);
- what was promised: the proposal, [reports/ieee-proposal/](../ieee-proposal/Beat2Body_Proposal.pdf);
- earlier findings:
  - [2026-11-19_progress](../2026-11-19_progress/README.md) (data, first models);
  - [2026-11-20_feet](../2026-11-20_feet/README.md) (foot sliding);
  - [2026-11-22_physics](../2026-11-22_physics/README.md) (jumps and gravity).

## 2. The story

1. **Task.** Generate a 2D dancer from music and a genre label (AIST, front camera, 10 genres) with an EDGE-style
   transformer diffusion model, adapted to 2D keypoints.
2. **Making 2D work.** On-screen keypoints change size with the camera and with floor work. We added:
   - per-dancer scaling and a bone-length loss, so limbs keep their size;
   - an energy loss, because without it the dancer barely moved (BeatPow 0.20).
3. **Feet and physics.** Generated dancers slid on planted feet and floated in jumps. We fixed this in steps:
   - a foot-contact loss on the real dancer's planted steps (4.1);
   - a gravity loss, so jumps fall at g (6.1, the base model);
   - a heel/toe contact head, the most correct feet (6.2).
4. **Result.** 6.1 has the best overall balance. Its kinetic FID is 17.2, against 23.7 before the foot fix, and
   its jumps fall exactly like real ones (0.0194 = real). Its planted feet slide 2× as much as real dancers', down
   from 4× in 4.1.
5. **What is left.**
   - The models move too much in house, hip-hop, lock and pop.
   - Body size varies more than real (BoneCV 0.25 vs 0.17).
   - Ballet jazz and break are the hardest genres.
   - Pose quality (FID_p) and correct feet still trade off against each other: 4.4b has the best poses, 6.2 the
     best feet.

## 3. Suggested structure of the summary, with sources

| Section | Say | Numbers and sources |
|---|---|---|
| Data | 1,410 front-camera AIST videos, 10 genres, DWPose → COCO-17, cleaned. Train / val split by video. One song per genre held out for test: 10 songs, 769 five-second windows. | MODELS.md "Shared by every run"; `docs/pipeline_2d.md` |
| Model | EDGE-style transformer diffusion, 46.9M parameters, 38 features per frame, DDIM 50 steps, classifier-free guidance 2. Long dances are made of overlapping 5 s windows. | MODELS.md "Shared by every run" |
| Losses added for 2D | Bone length, dancer scale, energy, foot contact + root acceleration, gravity, contact head. One line each on why. | MODELS.md "Design options" and "Lineage" |
| Experiments | 27 training runs, each changing one thing from its parent. 39.7 GPU hours on SageMaker. | `runs.csv`, `aws_jobs.csv`, README "Compute" |
| Main results | Headline table: 6.1, 6.2, 6.3, 4.4b, 4.1 and the real reference. | README "Headline"; `test_metrics.csv`; `figures/test_metrics.png` |
| Ablation path | How FID and foot sliding changed along 2.1b.1 → 4.1 → 6.1 → 6.2. | `test_metrics.csv` (columns `FID_k`, `FID_p`, `stance_drift`, `flight_acc_y_median`) |
| Per genre | Ballet jazz and break are hardest for the feet. Over-energy is concentrated in house, hip-hop, lock and pop. | `figures/genre_ratios.png`; `genre_metrics.csv`; `2026-11-24_genres/README.md` |
| Contact head (6.2) | The heel/toe contact is predicted with 94% / 85% accuracy and is well calibrated (ECE 0.006). | `contact_head.csv` |
| Qualitative | 2–3 frames or a short clip from the comparison videos; describe sliding and shrinking with timestamps. | HF `reports/2026-11-23_v6/videos/`; `2026-11-24_genres/REVIEW.md` (if Task C is done) |
| Limitations | 2D only (turning away looks like shrinking); FID noise about ±1; over-energy; body-size variation; the open items in §5. | README "Comparability" |
| Next steps | Stage D (soft foot lock using the contact head); 4.4b + gravity; a genre classifier. | README "Open questions" |

## 4. Rules for quoting numbers

- **Always give the real reference next to a model's number.**
  - Real training dances against the test songs score FID_k 3.5 and FID_p 6.9, so FID 17 is not "close to real".
  - Speed and BeatPow: 1 = the real test dances; real training dances give 0.97 and 0.80.
- **Use only the `feet2_raw_genre` rows** for the five candidates. For other runs, quote the models' FIDs. Never
  quote the old real reference rows (16.5 / 16.5): they covered only 3 genres.
- **FID differences below about 1 are noise.**
- **Don't compare FIDs across genres**, not even as ratios. For genre difficulty, use stance drift ÷ real and
  BoneCV ÷ real.
- **Style is not error.** The number of jumps, airborne time and how often no foot is planted can differ from real
  without being wrong. Call errors only from the per-event measures:
  - stance drift;
  - jump fall rate;
  - floor penetration;
  - root jitter;
  - proportion drift.
- **Validation loss can't be compared between models**: each model's loss includes different terms.
- **Don't call 6.3 the best model** because of its FID_k of 13.2. Its planted feet slide 5× as much as real
  dancers' (0.115), and it turns away and shrinks on screen.
- **BAS (beat alignment) is not a good timing measure in 2D.** A jittered frozen pose scores above real dance
  (shown in the proposal). Use BeatPow, and say so.

## 5. Proposal items: what to report as done or not done

| Proposal item | Status | Where |
|---|---|---|
| 2D EDGE with dancer scaling and bone loss | Done | MODELS.md, runs 2.1 → 2.1b |
| Energy loss and beat-band power metric | Done; the energy loss inflated limbs at first (fixed in 2.1b.2 / 4.4) | MODELS.md "Lineage" |
| Beat-relative attention | Done, no measurable gain (3.1, 3.2); dropped | MODELS.md |
| Separate music / genre guidance; shifted-beat test | Probes run on 2.1b and 2.3 only (`runs/<job>/probe_beat_shift*.json`, `probe_guidance.json` on HF); not summarized yet | Ask Sizhe before quoting |
| Comparison of three pose estimators | Data extracted for all three (HF `SizheZ03/AISTDance_{dwpose,openpose,mediapipe}`); models trained on DWPose only | Report as not done |
| Kinematic decoder / phrase planning | Not done; the contact head (6.2) is the supervised contact part | Report as future work |
| Held-out evaluation with rhythm and genre controls | Held-out songs: done. Genre classifier: not done | This folder |
| Physics (not in the proposal) | Added: gravity loss, contact head | MODELS.md 6.x |

## 6. Checklist before sending

- [ ] Every number has its source file and its real reference.
- [ ] The main table uses `feet2_raw_genre` values (README headline / `test_metrics.csv` with `protocol` =
      `feet2_raw_genre`).
- [ ] Figures come from `figures/`, or are regenerated with `python scripts/collect_report.py build`.
- [ ] Items not done in §5 are reported as not done.
- [ ] No tokens, AWS account numbers or private Hugging Face links are in public material. The Hugging Face runs
      repo is private: describe it, don't link it in a public report.
