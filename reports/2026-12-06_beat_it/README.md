# 8.1: test metrics and videos (2026-12-06)

8.1 = 6.1 plus a Beat-It-style beat input. It has its own beat encoder joined to the music stream by a transformer fusion. In training, the beat input comes from the real dancer's kinematic beats. A beat-alignment loss (weight 0.5, applied at diffusion steps t < 500) runs through a frozen beat-distance estimator. At test time the model gets the music beats: either every beat, or every other beat (`--beat-stride 2`).

Compared here: **6.1** (base model), **8.1 with every beat**, and **8.1 with every other beat**. All three use the test split (769 windows of 5 s) and the same evaluation (`feet2_raw_genre`).

## Summary

- **8.1 hits the beat, but the motion breaks down.** BAS rises from 0.23 to 0.71, but FID_k goes from 17.6 to 1454.
- **The head is the worst part.** Head acceleration is 10.8× the real dancer's, 90% of head movement is at 4 Hz or faster, and in a quarter of frames the head turns more than 15° within 1/30 s. The face points are not in the bone-length loss, yet they are 5 of the 17 joints in the joint speed that defines the beats.
- **Real dancers do not stay on the beat at frame level.** Only 28% of a real dancer's kinematic beats fall within 2 frames of a music beat; against another song's beats the figure is 21%. Real BAS (0.229) equals BAS with the wrong music (0.230). 8.1's 0.71 therefore exceeds every real dancer: it optimizes the metric rather than imitating dancers.
- **Every other beat halves the beat measures, but the jerky motion stays.** BAS falls to 0.36 and acceleration falls only from 2.8× to 2.2× real.
- **Some measures improve in 8.1:**
  - the figure turns side-on less often (18.8% of frames vs 27.8%; real 8.0%);
  - body size drifts less over a long dance (torso variation 0.130 vs 0.192; real 0.105);
  - bone lengths vary less (BoneCV 0.204 vs 0.248; real 0.167);
  - FID_p is lower than 6.1's in 6 of 10 genres.

## 1. Test metrics (769 windows)

| | FID_k ↓ | FID_p ↓ | Div_k | Div_p | BAS | BAP | PFC | Speed | BeatPow | BoneCV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real (test) | 0 | 0 | 7.81 | 9.87 | 0.229 | 0.295 | 0.032 | 1.00 | 1.00 | 0.167 |
| Real dance + other music | 0 | 0 | 7.81 | 9.87 | 0.230 | 0.299 | 0.032 | 1.00 | 1.00 | 0.167 |
| Real (train windows) | 3.49 | 6.89 | 6.75 | 8.89 | 0.243 | 0.295 | 0.032 | 0.97 | 0.80 | 0.166 |
| **6.1** | **17.6** | **20.8** | 6.20 | 10.37 | 0.233 | 0.314 | 0.020 | 1.19 | 1.42 | 0.248 |
| 8.1, every beat | 1454.3 | 28.5 | 23.68 | 11.04 | 0.714 | 0.794 | 0.027 | 1.74 | 1.33 | 0.204 |
| 8.1, every other beat | 700.6 | 33.3 | 21.64 | 12.91 | 0.355 | 0.518 | 0.028 | 1.42 | 1.20 | 0.178 |

In the column headers, ↓ marks lower as better. For Speed and BeatPow, 1 means the same as real. For BAS and BAP, the real-dancer value is the reference, not a floor: the real dancer scores the same with the wrong music. 8.1's Div_k of 23.7 is not extra variety. Div_k is built from velocities and accelerations, and the shaking inflates them.

### Feet, physics, size and facing

| | Planted ankle | No foot down | Root jitter | Stance drift | Jumps | Fall faster than g | Size p10 | Shoulder width | Side-on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real | 0.0082 | 40.1% | 0.0125 | 0.022 | 462 | 1.48% | 0.895 | 0.606 | 8.0% |
| 6.1 | 0.0045 | 31.7% | 0.0109 | 0.050 | 450 | 0.48% | 0.864 | 0.494 | 27.8% |
| 8.1, every beat | 0.0086 | 44.9% | 0.0163 | 0.059 | 575 | 0.86% | 0.858 | 0.590 | 18.8% |
| 8.1, every other beat | 0.0072 | 41.9% | 0.0125 | 0.086 | 333 | 0.36% | 0.811 | 0.588 | 17.7% |

The ankle, jitter and drift values are in torso lengths per frame. Shoulder width is relative to torso length; facing the camera is about 0.5–0.7.

### Long dances (10 songs × 20 s; variation over the piece)

| | Torso | Thigh | Height | Size trend | Width trend |
|---|---:|---:|---:|---:|---:|
| Real | 0.105 | 0.103 | 0.128 | 1.008 | 0.876 |
| 6.1 | 0.192 | 0.138 | 0.170 | 1.005 | 1.461 |
| 8.1, every beat | 0.130 | 0.112 | 0.138 | 0.999 | 1.210 |

The every-other-beat log was cut off before this table. The job was still running when the logs were copied, and the stride-2 run also wrote to the same result file name as the every-beat run (see Notes).

### By genre (FID against each genre's training windows)

| Genre | Windows | FID_k 6.1 | FID_k 8.1 | Reference k | FID_p 6.1 | FID_p 8.1 | Reference p | Speed 6.1 | Speed 8.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ballet jazz | 76 | 61.9 | 3599.6 | 14.4 | **118.4** | 198.6 | 19.5 | 0.90 | 1.48 |
| break | 92 | 112.5 | 1095.0 | 32.9 | **128.9** | 201.8 | 62.2 | 1.00 | 1.12 |
| house | 53 | 33.1 | 3367.8 | 2.7 | 78.0 | **74.8** | 7.1 | 1.42 | 2.19 |
| krump | 64 | 20.5 | 1976.6 | 7.9 | 49.1 | **47.9** | 6.4 | 1.00 | 1.47 |
| LA hip-hop | 56 | 32.4 | 1803.6 | 2.9 | **16.3** | 31.0 | 3.1 | 1.43 | 2.12 |
| lock | 68 | 15.9 | 935.2 | 2.6 | 45.7 | **44.2** | 3.1 | 1.35 | 1.55 |
| middle hip-hop | 56 | 30.3 | 1953.7 | 3.5 | 56.3 | **45.7** | 4.0 | 1.48 | 2.02 |
| pop | 120 | 18.7 | 630.0 | 1.9 | 34.1 | **11.4** | 2.0 | 1.76 | 2.89 |
| street jazz | 120 | 6.2 | 729.8 | 3.4 | **40.8** | 165.4 | 33.7 | 1.23 | 2.75 |
| waack | 64 | 11.3 | 859.5 | 6.5 | 36.6 | **26.4** | 8.3 | 1.03 | 1.17 |

In the FID_p columns, bold marks the lower of 6.1 and 8.1. 6.1 has the lower FID_k in every genre. The reference columns compare real test windows with real training windows of the same genre, which is about the best a model can reach.

## 2. How closely real dancers follow the beat

All 236 test videos (2,865 kinematic beats of real dancers). Each video is measured against its own music's beats and against the beats of another song of the same genre.

| | Own music | Another song |
|---|---:|---:|
| Dancer's kinematic beats within 2 frames of a music beat (BAP) | 28.4% | 20.7% |
| … within 4 frames | 52.0% | 41.6% |
| Music beats with a dancer's beat within 2 frames | 15.4% | 13.4% |
| Phase concentration (1 = always the same point in the beat, 0 = spread evenly) | 0.070 | 0.007 |
| Kinematic beats per music beat | 0.53 | – |

![phase of real kinematic beats within the music beat](figures/real_beat_phase.png)

Real dancers lean slightly toward the beat (more beats at phase 0, a little over chance), but the effect is small. Their speed minima fall almost anywhere in the beat, and they make about one for every two music beats. Two reasons, both likely:

- Dancers don't stop on every beat; they hold, turn and flow through beats.
- A speed minimum of 2D keypoints catches any slow moment (a hold, a turn seen from the side), not only accents.

So pushing BAS or BAP toward 1 means asking for something real dancers don't do. A generated dance should land near the real values: BAS ≈ 0.23 and BAP ≈ 0.30 on this split.

## 3. Head movement

The head point is the mean of the five face points (nose, eyes, ears), measured relative to the neck (the shoulder midpoint). One video per genre, 20 s each.

| | Head acceleration | × real | 99th-percentile head turn per frame | Frames with a turn > 15° | Head movement at ≥ 4 Hz |
|---|---:|---:|---:|---:|---:|
| Real | 0.0111 | 1.0 | 15.5° | 1.5% | 10% |
| 6.1 | 0.0136 | 1.2 | 25.3° | 2.8% | 10% |
| 8.1, every beat | 0.1200 | **10.8** | 108.3° | **24.7%** | **90%** |
| 8.1, every other beat | 0.0896 | 8.1 | 78.5° | 14.6% | 88% |

<details><summary>Per video</summary>

| Video | | Head acceleration | 99th-percentile turn | > 15° | ≥ 4 Hz |
|---|---|---:|---:|---:|---:|
| ballet jazz | real | 0.0157 | 18.6° | 2.3% | 8% |
| | 6.1 | 0.0122 | 29.1° | 2.5% | 8% |
| | 8.1 | 0.1279 | 50.2° | 17.0% | 89% |
| | 8.1, every other beat | 0.0998 | 36.3° | 13.0% | 87% |
| break | real | 0.0101 | 24.0° | 3.2% | 10% |
| | 6.1 | 0.0156 | 45.4° | 7.7% | 10% |
| | 8.1 | 0.0877 | 131.9° | 18.5% | 88% |
| | 8.1, every other beat | 0.0706 | 112.3° | 18.2% | 86% |
| house | real | 0.0097 | 8.4° | 0.0% | 10% |
| | 6.1 | 0.0147 | 20.5° | 1.5% | 10% |
| | 8.1 | 0.1656 | 149.0° | 46.9% | 88% |
| | 8.1, every other beat | 0.1186 | 95.0° | 32.9% | 80% |
| krump | real | 0.0116 | 19.2° | 2.2% | 9% |
| | 6.1 | 0.0119 | 14.6° | 1.0% | 14% |
| | 8.1 | 0.1251 | 91.2° | 18.0% | 94% |
| | 8.1, every other beat | 0.0998 | 64.9° | 4.3% | 92% |
| LA hip-hop | real | 0.0088 | 8.3° | 0.2% | 13% |
| | 6.1 | 0.0133 | 20.4° | 1.5% | 10% |
| | 8.1 | 0.1140 | 94.2° | 21.7% | 91% |
| | 8.1, every other beat | 0.0832 | 68.3° | 7.4% | 89% |
| lock | real | 0.0105 | 14.5° | 0.8% | 9% |
| | 6.1 | 0.0138 | 21.7° | 2.8% | 11% |
| | 8.1 | 0.0993 | 133.3° | 25.9% | 92% |
| | 8.1, every other beat | 0.0653 | 94.3° | 12.0% | 93% |

</details>

The head is far worse than the body (body acceleration is about 2–3× real; see section 4). This is the likely reason:

- The five face points are not in the bone-length loss (`BODY_BONES` in `model/diffusion.py` leaves out the face), so nothing ties the head to the shoulders.
- They are still 5 of the 17 joints averaged into the joint speed that defines kinematic beats (`evaluate.kinematic_beats`, `data.motion_beats`).
- The beat estimator reads the velocities of all 17 joints.

Flicking the head is therefore the cheapest way to create a speed dip on the beat.

## 3b. Limb lengths (on-screen, same six videos)

| Bone | | Variation (CV) | Mean change per frame | Frames changing > 10% in 1/30 s | Longest / shortest (p95 / p5) |
|---|---|---:|---:|---:|---:|
| Shin | Real | 0.177 | 3.2% | 6.6% | 1.86 |
| | 6.1 | 0.217 | 3.2% | 5.7% | 2.58 |
| | 8.1, every beat | 0.218 | 4.4% | **10.5%** | **2.99** |
| | 8.1, every other beat | 0.206 | 4.0% | 8.3% | 2.42 |
| Thigh | Real | 0.135 | 2.1% | 1.4% | 1.56 |
| | 6.1 | 0.184 | 2.7% | 4.2% | 1.97 |
| | 8.1, every beat | 0.156 | 3.0% | 3.9% | 1.70 |
| | 8.1, every other beat | 0.199 | 3.3% | 6.2% | 2.23 |
| Torso | Real | 0.134 | 1.6% | 0.3% | 1.75 |
| | 6.1 | 0.215 | 2.5% | 2.3% | 2.69 |
| | 8.1, every beat | 0.172 | 2.7% | 2.1% | 1.92 |
| | 8.1, every other beat | 0.207 | 2.4% | 1.8% | 2.83 |
| Forearm | Real | 0.339 | 10.7% | 36.7% | 4.01 |
| | 6.1 | 0.464 | 8.0% | 27.4% | 5.56 |
| | 8.1, every beat | 0.423 | 8.4% | 28.9% | 5.64 |
| | 8.1, every other beat | 0.387 | 6.3% | 20.0% | 4.48 |

On-screen lengths vary in real video too, because limbs foreshorten as they turn. The comparison that matters is against the real row.

- **Shins:** in 8.1 the shin snaps by more than 10% in a single frame in 10.5% of frames (real: 6.6%), and its longest/shortest ratio is 2.99 (real: 1.86). The snapping is worst in ballet jazz and break (8.3% average change per frame in break, against 5.4% real).
- **6.1 has the range problem too:** its shins reach 2.58× from shortest to longest. 8.1 adds the frame-to-frame snapping on top.
- **Forearms:** the real forearm changes 10.7% per frame. That is keypoint-detection noise in the training data itself, and both models are smoother than it.

## 4. Body movement in the reference videos

One 20 s dance per genre. Acceleration is relative to the real dancer on the same song.

| Video | Music beats/s | Real beats/s | 6.1 beats/s | 6.1 acceleration | 8.1 beats/s | 8.1 acceleration | 8.1 every other beat: beats/s | 8.1 every other beat: acceleration |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ballet jazz | 1.85 | 0.75 | 0.95 | 1.0× | 1.45 | 2.5× | 0.80 | 2.1× |
| break | 2.00 | 1.25 | 1.05 | 1.3× | 1.50 | 2.1× | 1.20 | 2.0× |
| house | 2.20 | 1.05 | 1.10 | 1.2× | 1.55 | 3.2× | 1.10 | 2.5× |
| krump | 2.20 | 1.00 | 1.15 | 1.1× | 1.70 | 2.9× | 1.10 | 2.4× |
| LA hip-hop | 2.00 | 1.10 | 1.15 | 1.3× | 1.75 | 2.8× | 1.00 | 2.2× |
| lock | 1.70 | 0.95 | 1.10 | 1.4× | 1.60 | 2.4× | 1.00 | 1.7× |

Share of whole-body movement (joint-velocity power) in each frequency band, averaged over the six videos:

| | Below 1 Hz | 1–4 Hz | **4–8 Hz** | 8–15 Hz |
|---|---:|---:|---:|---:|
| Real | 0.24 | 0.70 | **0.05** | 0.01 |
| 6.1 | 0.27 | 0.66 | **0.04** | 0.03 |
| 8.1, every beat | 0.11 | 0.41 | **0.43** | 0.06 |
| 8.1, every other beat | 0.14 | 0.48 | **0.32** | 0.06 |

8.1's extra movement is a fast pumping at 4–8 Hz, two to three times the beat rate. It is not frame-to-frame noise (8–15 Hz stays small). With every other beat, the beat rate comes out right (1.0–1.2 per second, like the real dancer), but the pumping remains. That points to the training (most likely the beat loss) rather than to the beat input.

**Joint speed, house, 5–11 s.** Grey lines are music beats; red dots are kinematic beats.

![joint speed, house](figures/speed_house.png)

![joint speed, LA hip-hop](figures/speed_la_hiphop.png)

## 5. Videos

Each video shows the real dancer on the left and the generated dance on the right, 20 s with the music; the frame flashes on each music beat. The `.mp4` files are local copies in `runs/` (not in git).

| Genre | 6.1 | 8.1, every beat | 8.1, every other beat |
|---|---|---|---|
| ballet jazz | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_ballet_jazz_gJB_sFM_c01_d07_mJB3_ch04.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/dance_ballet_jazz_gJB_sFM_c01_d07_mJB3_ch04.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report_stride2/dance_ballet_jazz_gJB_sFM_c01_d07_mJB3_ch04.mp4) |
| break | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_break_gBR_sFM_c01_d04_mBR4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/dance_break_gBR_sFM_c01_d04_mBR4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report_stride2/dance_break_gBR_sFM_c01_d04_mBR4_ch05.mp4) |
| house | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_house_gHO_sFM_c01_d19_mHO4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/dance_house_gHO_sFM_c01_d19_mHO4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report_stride2/dance_house_gHO_sFM_c01_d19_mHO4_ch05.mp4) |
| krump | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_krump_gKR_sFM_c01_d28_mKR5_ch06.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/dance_krump_gKR_sFM_c01_d28_mKR5_ch06.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report_stride2/dance_krump_gKR_sFM_c01_d28_mKR5_ch06.mp4) |
| LA hip-hop | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_la_hiphop_gLH_sFM_c01_d16_mLH4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/dance_la_hiphop_gLH_sFM_c01_d16_mLH4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report_stride2/dance_la_hiphop_gLH_sFM_c01_d16_mLH4_ch05.mp4) |
| lock | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_lock_gLO_sFM_c01_d13_mLO2_ch03.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/dance_lock_gLO_sFM_c01_d13_mLO2_ch03.mp4) | [video](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report_stride2/dance_lock_gLO_sFM_c01_d13_mLO2_ch03.mp4) |

8.1 training progress (the same validation clip at several checkpoints): [ballet jazz](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/progress_ballet_jazz_gJB_sBM_c01_d07_mJB0_ch05_0000.mp4), [break](../../runs/beat2body-diffusion-v81-25fb7d9e-2026-12-06-16-53-26-127/report/progress_break_gBR_sFM_c01_d06_mBR2_ch16_0300.mp4).

### Filmstrips (1.2 s at 10 frames per second)

Rows from top to bottom: **real dancer**, **6.1**, **8.1 with every beat**, **8.1 with every other beat**. A yellow frame marks a music beat.

**House (6.0–7.2 s).** In row 3, the 8.1 figure goes from a narrow side view to a wide front view with arms flung out and back again within about 0.3 s.

![house](figures/strip_house.png)

**LA hip-hop (10.0–11.2 s)**

![LA hip-hop](figures/strip_la_hiphop.png)

**Ballet jazz (8.0–9.2 s).** The real dancer is side-on and small. 6.1 is a thin side-on figure. 8.1 is bent over with the head snapping position frame to frame.

![ballet jazz](figures/strip_ballet_jazz.png)

**Krump (8.0–9.2 s)**

![krump](figures/strip_krump.png)

**Break (8.0–9.2 s)**

![break](figures/strip_break.png)

**Lock (8.0–9.2 s)**

![lock](figures/strip_lock.png)

## 5b. BPL and IMC (the measures from MMC-Dance, Patro & Li, arXiv 2612.01167)

Implemented in `beat2body/coupling.py` (`python -m beat2body coupling real | report`).

- **Motion signal:** whole-body quantity of motion, the mean joint displacement per frame. It uses the 12 body joints plus one head point (the mean of the face points), close to SMPL's single head joint.
- **BPL (Beat-Phase Locking):** band-pass the motion signal at the beat frequency (total bandwidth 0.15 × beat frequency) and take its phase. BPL is the magnitude of the average phase difference to the music's beat phase, over the clip minus 4 s at each end. It ignores a constant offset, so on-beat and steady off-beat movement score the same.
- **Band share:** the share of the motion variance inside the beat band.
- **IMC (Intensity–Motion Coupling):** correlation between the motion signal and the audio loudness (RMS), both smoothed over 0.5 s.

**Synthetic checks.** A sway locked to the beat scores BPL 1.00, and shifting its phase leaves that unchanged. A sway 7% off tempo scores 0.00. A random walk scores 0.33, roughly chance for a 12–30 s clip. A small bounce scores 0.98 with a band share of about 0, the paper's "weak component" caveat; this is why the band share is reported alongside.

### Real dance, own music vs mismatched music (210 videos of at least 16 s, 60 songs, all splits)

| Measure | Own | Mismatched | Difference | 95% CI | p | Separates own from wrong music? |
|---|---:|---:|---:|---|---:|---|
| BPL, same-tempo songs (paper's protocol, grid rescaled) | 0.520 | 0.520 | 0.000 | [0.000, 0.000] | 0.94 | No, by construction (see below) |
| BPL, nearest different-tempo songs | 0.520 | 0.156 | +0.364 | [+0.309, +0.418] | 0.0001 | Yes: the dancer follows the song's tempo |
| IMC | 0.032 | 0.004 | +0.028 | [−0.008, +0.064] | 0.066 | No |
| BAS | 0.264 | 0.257 | +0.007 | [−0.006, +0.020] | 0.16 | No |

Every AIST beat grid is perfectly regular (one fixed tempo per song, no variation in the beat interval). A same-tempo grid rescaled to the song's tempo therefore equals the true grid up to an offset, which BPL ignores. On AIST, BPL can only show that a dance keeps a steady rhythm at the song's tempo; it cannot show that the movement sits on the beat. IMC and BAS show no reliable own-music advantage in real dance here. AIST tracks have nearly constant loudness, so IMC has little to follow.

Real-dance BPL varies widely: the 10th, 50th and 90th percentiles are 0.22, 0.53 and 0.83. The band share has a median of 0.050 and a 90th percentile of 0.109.

### Generated long dances (the six reference videos, 12 s scored per video)

| | BPL | BPL, different-tempo song | Band share | IMC | BAS |
|---|---:|---:|---:|---:|---:|
| Real dancer (same six videos) | 0.481 | 0.349 | 0.082 | 0.214 | 0.254 |
| 6.1 | 0.483 | 0.250 | 0.051 | −0.101 | 0.266 |
| 8.1, every beat | **0.941** | 0.150 | **0.310** | 0.049 | 0.666 |
| 8.1, every other beat | 0.690 | 0.279 | 0.069 | 0.103 | 0.375 |

BPL per video, with the band share in brackets:

| Genre | Real | 6.1 | 8.1 | 8.1, every other beat |
|---|---|---|---|---|
| ballet jazz | 0.56 (0.01) | 0.18 (0.05) | 0.92 (0.09) | 0.57 (0.02) |
| break | 0.85 (0.15) | 0.56 (0.06) | 0.86 (0.26) | 0.49 (0.11) |
| house | 0.54 (0.02) | 0.75 (0.04) | 0.97 (0.27) | 0.67 (0.13) |
| krump | 0.29 (0.13) | 0.63 (0.06) | 0.97 (0.26) | 0.84 (0.07) |
| LA hip-hop | 0.14 (0.02) | 0.34 (0.04) | 0.94 (0.38) | 0.75 (0.07) |
| lock | 0.50 (0.17) | 0.43 (0.06) | 0.98 (0.60) | 0.81 (0.02) |

- **6.1 is already at the real dancers' level on BPL:** 0.48 against 0.48 on the same videos and 0.52 across all long real videos.
- **8.1 over-locks:** BPL 0.94 with a band share of 0.31, about six times real and far above the real 90th percentile (0.11). That is the 4–8 Hz pumping again, seen by a different measure.
- **IMC is not usable here:** real dance shows no reliable own-music IMC, so the six-video IMC values are noise.
- **The generated sample is small:** six videos of 12 s each, while real BPL ranges from 0.22 to 0.83 between videos. A larger sample of 6.1 long dances is needed before concluding that 6.1 matches real dancers.

## 6. What this means

1. **BAS and BAP need a target, not a direction.** Real dancers score BAS 0.23 and BAP 0.30, the same as with the wrong music. A model scoring far above that is doing something real dancers don't, and 8.1 got there by shaking.
2. **The beat loss found a shortcut through the head.** The face points are free to move (no bone constraint) and count for 5 of 17 joints in the speed signal the loss reads.
3. **The pumping is learned, not caused by the beat density at test.** Every other beat gives the right beat rate and still shows 4–8 Hz pumping and 8× head acceleration.
4. **Not everything in 8.1 is worse.** It faces the camera more like a real dancer (side-on 18.8% vs 27.8%), drifts less in body size over 20 s, and its FID_p is lower than 6.1's in 6 of 10 genres. Some of that may come from the beat encoder and fusion rather than the loss, which is worth isolating.

5. **On AIST, BPL measures tempo following and nothing finer.** It is the only one of BPL, IMC and BAS that separates a real dancer's own music from wrong music, and only from wrong music at a different tempo. On the six reference videos 6.1 already matches real dancers, while 8.1 overshoots. A guidance critic in the MMC-Dance style would have little measurable gap to close for 6.1. The visible problems (head, shins) are motion quality, not beat coupling.

Not yet decided: what 8.1a changes (for example the beat loss off, face points excluded from the beat signal, or both).

## Notes

- **Files** (`reports/2026-12-06_beat_it/`):
  - evaluation logs: `ev-81-3123477.out`, `ev-81-s2-3123478.out` (cut off during the long-dance pass), `ev-61-bap-3123479.out`;
  - result JSON: `v81-…__eval_test_feet2_raw_genre.json`, the every-beat run (`beat_stride` = 1).
- **Overwritten result file.** Both 8.1 evaluations wrote `eval_test_feet2_raw_genre.json`, so on NOTS the every-other-beat run has since overwritten the every-beat file. The pushed copy is the every-beat one. A local, uncommitted change to `evaluate.py` adds `_stride2` to the file name when `--beat-stride 2` is used.
- **8.1 run settings:**
  - `--beat-encoder --beat-source motion --beat-est-weight 0.5 --beat-est-max-t 500`;
  - beat estimator MAE 1.09 frames (baseline 4.46);
  - best validation loss at step 22,000 (0.456), rising to 0.471 by step 30,000.
- **Method details:**
  - frequency bands use the FFT of joint velocities over each 20 s video;
  - head numbers use the mean of the five face points relative to the shoulder midpoint;
  - the real-dancer beat study uses full test videos and the same kinematic-beat detector as BAS / BAP (σ = 5).
