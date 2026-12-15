# Does 6.1 follow tempo, and can sampling-time guidance make it? (2026-12-06)

Model: 6.1 (`v61-ca5ef8bf`), unchanged weights. This report covers two tests:

1. **The tempo-stretch probe:** play the same music faster or slower and check whether the dance's tempo changes with it.
2. **Tempo guidance:** while sampling, nudge the motion toward the song's tempo using a small tempo critic trained on real dance.

## Summary

- **6.1 ignores tempo.** With the music 0.8× or 1.25× as fast, the dance's tempo moves 0–2% as much as a real dance's does (±2%). Whether a window shifts the right way is a coin flip (0.48–0.54; real 0.79–0.81). Stretching only the beat inputs gives the same result, so the model uses neither the audio's tempo nor the beat grid.
- **Guidance gives the dance the song's tempo, by our tempo measure.**
  - Music-fit `tempo_acc` goes 0.191 → 0.215 → 0.285 → **0.475** at eta 0 / 0.01 / 0.03 / 0.1 (real dancers 0.551, chance 0.167).
  - At eta 0.1, FID_k rises 17.6 → 20.8, and head acceleration rises 18% (0.0119 → 0.0140; real 0.0095).
  - FID_p improves (20.8 → 18.6). Shin snaps and the 4–8 Hz share stay at or below real, so the 8.1 failure (43% of velocity power at 4–8 Hz) does not return.
- **The separately trained music scorer does not see the change.** Song matching stays at 0.25–0.27 (real 0.706) and timing matching at 0.20–0.23 (real 0.576).
  - `tempo_acc` and the critic both ask whether the movement repeats at the song's period, so the rise in `tempo_acc` partly just confirms the guide did what it was built to do.
  - In the six test videos (section 5), the guided dance is the same choreography as the unguided one, slightly re-timed. The legs gain a spectral peak at the beat (clearest in LA hip-hop), and head acceleration rises in every video.
- **Beat lock does not change** (0.026–0.028; real 0.051). This is expected: the guide aims at tempo, not at when the moves land.

## 1. Tempo-stretch probe (6.1, 256 validation windows)

Each window's music is stretched in time by the factor, and the model generates from it. Two ways of stretching:

- **all:** every music feature;
- **beats:** only the beat inputs (beat phase and beat spikes), with the audio features left unchanged.

How the columns are measured:

- **Response:** how much better the motion's period fit gets at the new tempo than at the old one.
- **Follow:** response ÷ the response of the real dance stretched by the same factor. 1 means it follows like real dance; 0 means it ignores the tempo.
- **Moved:** share of windows whose fit moved toward the new tempo. 0.5 is chance.

| Stretch | Factor | Follow | ± s.e. | Moved | Speed | Real stretched: moved |
|---|---|---|---|---|---|---|
| all | 0.80 | 0.02 | 0.02 | 0.48 | 1.020 | 0.81 |
| beats | 0.80 | 0.02 | 0.02 | 0.54 | 1.024 | 0.81 |
| all | 1.25 | −0.02 | 0.02 | 0.50 | 1.011 | 0.79 |
| beats | 1.25 | −0.00 | 0.03 | 0.48 | 1.013 | 0.79 |

The median beat period is 18 frames (100 BPM at 30 fps). Movement speed does not change either. This matches the earlier beat-shift probe (follow −1.43; lock no better than on a random grid): 6.1 reads the genre from the music, not its timing.

## 2. Tempo critic

The critic is a 13-parameter model: 12 weights plus one scale.

- **Input:** for four body regions (root, torso, arms, legs; the face is left out), how strongly each region's speed repeats at 0.5×, 1× and 2× the beat frequency. The measure ignores where the beats fall.
- **Training:** on 3,423 real training windows, to pick the song's own tempo out of six wrong ones (ratios 0.75, 0.85, 0.92, 1.09, 1.18 and 1.33), with ±3% jitter. Training takes 10 s on CPU.

Results on 632 real validation windows:

| Task | Own music | Another song's tempo | Chance |
|---|---|---|---|
| Own tempo among the six wrong-tempo ratios | 0.491 | 0.092 | 0.143 |
| Own tempo among the genre's song tempos | 0.530 | 0.098 | 0.167 |

Weights (after softplus) per region and harmonic:

| Region | 0.5× beat | 1× beat | 2× beat |
|---|---|---|---|
| root | 0.82 | 0.42 | 0.02 |
| torso | 0.52 | 0.47 | 0.02 |
| arms | 0.62 | 0.82 | 0.05 |
| legs | 0.64 | 0.99 | **1.26** |

The legs carry the most weight, at twice the beat frequency (steps on half beats, or each foot on alternate beats). The root and torso count mainly at half the beat frequency, which fits the earlier finding that real dancers' motion peaks come about every other beat.

**How the guide works:** the song's beat period is read from the beat-phase inputs. At each sampling step with t < 600, the predicted clean motion x̂0 is moved along the gradient of log p(own tempo), against the six wrong tempos. The step is RMS-normalized and scaled by eta (see `beat2body/tempo_guide.py`).

## 3. Guidance sweep

### Music fit (632 validation windows)

| eta | tempo_acc | tempo_margin | lock | match_song | match_time |
|---|---|---|---|---|---|
| 0 | 0.191 | 0.013 | 0.006 | 0.253 | 0.195 |
| 0.01 | 0.215 | 0.032 | 0.027 | 0.274 | 0.225 |
| 0.03 | 0.285 | 0.058 | 0.028 | 0.266 | 0.217 |
| **0.1** | **0.475** | **0.145** | 0.026 | 0.256 | 0.233 |
| real | 0.551 | 0.204 | 0.051 | 0.706 | 0.576 |
| copy (same genre, other song) | 0.097 | −0.043 | 0.008 | 0.123 | 0.223 |
| frozen pose | 0.209 | 0.006 | 0.024 | 0.187 | 0.228 |

The eta 0 row is the 2026-12-05 run (`reports/2026-12-05_music_fit/`). Its seed and step count match, but it was generated by older code without the sampling hook.

At eta 0.01 the motion barely changes (identical FID below), yet lock jumps from 0.006 to 0.027 and both match scores rise by 0.02–0.03. So either that row is not a matched sample or these measures vary by that much from run to run. Treat differences below ~0.03 as noise. A rerun at eta 0 with the current code is in Next steps.

### Test metrics (769 windows; same seed, 50 steps, CFG 2)

| eta | FID_k | FID_p | Div_k | Div_p | BAS | BAP | PFC | Speed | BeatPow | BoneCV |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 17.62 | 20.77 | 6.20 | 10.37 | 0.233 | 0.314 | 0.020 | 1.190 | 1.422 | 0.248 |
| 0.01 | 17.63 | 20.74 | 6.20 | 10.36 | 0.231 | 0.307 | 0.020 | 1.190 | 1.421 | 0.248 |
| 0.03 | 17.79 | 20.46 | 6.18 | 10.32 | 0.229 | 0.299 | 0.020 | 1.189 | 1.415 | 0.248 |
| 0.1 | 20.75 | 18.58 | 6.04 | 10.02 | 0.226 | 0.281 | 0.017 | 1.190 | 1.359 | 0.246 |
| real (test) | 0 | 0 | 7.81 | 9.87 | 0.229 | 0.295 | 0.032 | 1.000 | 1.000 | 0.167 |

### Artifacts (the 8.1 failure modes) and long dances

`head_acc`: face-centre acceleration relative to the neck. `shin_snap`: share of frames with a shin-length change above 10%. `band_4_8`: share of limb velocity power at 4–8 Hz.

The long-dance columns are variation over the piece (std / mean) for 10 videos × 20 s.

| eta | head_acc | shin_snap | band_4_8 | Long: torso | Long: thigh | Long: height |
|---|---|---|---|---|---|---|
| 0 | 0.0119 | 0.0538 | 0.0616 | 0.192 | 0.138 | 0.170 |
| 0.01 | 0.0120 | 0.0536 | 0.0616 | 0.191 | 0.138 | 0.170 |
| 0.03 | 0.0122 | 0.0536 | 0.0621 | 0.191 | 0.138 | 0.170 |
| 0.1 | 0.0140 | 0.0534 | 0.0659 | 0.186 | 0.136 | 0.167 |
| real | 0.0095 | 0.0696 | 0.0899 | 0.105 | 0.103 | 0.128 |

For reference, 8.1 had head acceleration 10.8× real and 43% of velocity power at 4–8 Hz. Guidance at 0.1 raises head acceleration by 18%. The critic ignores the face, but its gradient reaches the face through the shared denoiser.

### By genre, FID_k (eta 0 → 0.1; each genre's reference in brackets)

| Genre | eta 0 | eta 0.1 | Genre | eta 0 | eta 0.1 |
|---|---|---|---|---|---|
| ballet jazz (14.4) | 61.9 | 63.3 | lock (2.6) | 15.9 | 17.0 |
| break (32.9) | 112.5 | 110.9 | middle hip-hop (3.5) | 30.3 | 34.6 |
| house (2.7) | 33.1 | 33.9 | pop (1.9) | 18.7 | **27.3** |
| krump (7.9) | 20.5 | 22.8 | street jazz (3.4) | 6.2 | 9.0 |
| LA hip-hop (2.9) | 32.4 | 35.4 | waack (6.5) | 11.3 | 13.1 |

Most of the FID_k rise comes from pop (120 windows, 18.7 → 27.3). FID_p goes down in 8 of the 10 genres.

## 4. What this means

1. **6.1 has no sense of tempo.** The tempo-stretch probe, the beat-shift probe and music fit all agree: the motion's period does not depend on the music's.
2. **Sampling-time guidance can add tempo without retraining, and without the 8.1 artifacts.** Training with a beat loss (8.1) made the model game a beat estimator with 4–8 Hz pumping. The guide here never gets that far: it targets the period alone, ignores the face, and is RMS-normalized.
3. **Whether it is real still needs checking.** `tempo_acc` and the critic measure nearly the same thing, and the separately trained scorer does not move. Two explanations are possible:
   - the scorer relies on cues other than tempo (style, energy);
   - the periodicity the guide adds is too faint for it to pick up.

   The videos favour the second explanation. The choreography is unchanged, and the beat-frequency component is added on top of it, which a scorer that looks at the whole dance can easily miss. A stronger effect would need either a larger eta (a bigger FID and head cost) or a model that changes its choreography with the tempo, which 6.1 does not (section 1).

## 5. Videos at eta 0.1 (six test dances, 20 s)

Each video shows the real dancer on the left and the generated dance on the right, with the music; the frame flashes on each music beat. The `.mp4` files are local copies in `runs/` (not in git). Both generated columns use the same seed, so they differ only by the guidance.

| Genre | 6.1 | 6.1 + tempo guidance 0.1 |
|---|---|---|
| ballet jazz | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_ballet_jazz_gJB_sFM_c01_d07_mJB3_ch04.mp4) | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_tg0.1/dance_ballet_jazz_gJB_sFM_c01_d07_mJB3_ch04.mp4) |
| break | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_break_gBR_sFM_c01_d04_mBR4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_tg0.1/dance_break_gBR_sFM_c01_d04_mBR4_ch05.mp4) |
| house | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_house_gHO_sFM_c01_d19_mHO4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_tg0.1/dance_house_gHO_sFM_c01_d19_mHO4_ch05.mp4) |
| krump | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_krump_gKR_sFM_c01_d28_mKR5_ch06.mp4) | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_tg0.1/dance_krump_gKR_sFM_c01_d28_mKR5_ch06.mp4) |
| LA hip-hop | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_la_hiphop_gLH_sFM_c01_d16_mLH4_ch05.mp4) | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_tg0.1/dance_la_hiphop_gLH_sFM_c01_d16_mLH4_ch05.mp4) |
| lock | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_ref/dance_lock_gLO_sFM_c01_d13_mLO2_ch03.mp4) | [video](../../runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635/report_tg0.1/dance_lock_gLO_sFM_c01_d13_mLO2_ch03.mp4) |

### Per video (each 20 s dance cut into four 150-frame windows, as the guide sees them)

- **Critic p(own):** the tempo critic's probability for the song's own tempo against the six wrong tempos (chance 0.14). Scored with a 500-step critic trained locally; the NOTS critic scores real validation dances the same (0.537 vs 0.530).
- **Fit margin:** music fit's period fit at the song's tempo minus its mean at the six wrong tempos.
- **Fit picks own:** windows (of 4) where that fit is highest at the song's tempo.
- **Change:** mean joint distance between the guided and unguided dance, in torso lengths.

| Genre | Beat period (frames) | Critic p(own): real / 6.1 / guided | Fit margin: real / 6.1 / guided | Fit picks own: real / 6.1 / guided | head_acc ×10³: real / 6.1 / guided | Change |
|---|---|---|---|---|---|---|
| ballet jazz | 16.4 | 0.12 / 0.12 / 0.26 | −0.022 / +0.106 / +0.152 | 0 / 1 / 2 | 15.8 / 12.1 / 14.6 | 0.25 |
| break | 15.0 | 0.50 / 0.15 / 0.55 | +0.197 / −0.021 / +0.070 | 2 / 1 / 1 | 10.1 / 15.5 / 17.0 | 0.15 |
| house | 13.8 | 0.44 / 0.16 / 0.48 | +0.155 / −0.054 / +0.030 | 2 / 0 / 1 | 9.7 / 14.7 / 16.4 | 0.18 |
| krump | 13.8 | 0.22 / 0.23 / 0.58 | +0.049 / +0.126 / +0.148 | 1 / 2 / 1 | 11.7 / 11.9 / 13.9 | 0.26 |
| LA hip-hop | 15.0 | 0.14 / 0.18 / 0.54 | +0.002 / +0.039 / +0.124 | 1 / 1 / 2 | 8.8 / 13.2 / 15.6 | 0.18 |
| lock | 18.0 | 0.20 / 0.15 / 0.53 | +0.192 / −0.109 / −0.015 | 2 / 0 / 0 | 10.6 / 13.8 / 14.9 | 0.25 |

- **The fit margin rises in all six videos** (by +0.02 to +0.09), and music fit picks the song's tempo in 7 of 24 windows (unguided 5, real 8). Six videos are too few to show more than the direction.
- **The critic rates the guided dances above the real dancers in five of six videos** (0.26–0.58 vs 0.12–0.50). On these videos the guide pushes periodicity at the beat past what the dancers themselves show. On the full validation set it still falls short of real (`tempo_acc` 0.475 vs 0.551).
- **Head acceleration rises in every video** (+8% to +21%), as in the test set.

### What changes: the same dance, re-timed slightly

The filmstrips show the **real dancer**, **6.1** and **6.1 with guidance 0.1** (top to bottom; 1.2 s at 10 frames per second; a yellow frame marks a music beat). The guided dance keeps the unguided choreography pose for pose. The changes are small shifts in when and how fast the limbs move (0.15–0.26 torso lengths on average).

**House (6.0–7.2 s)**

![house](figures/strip_house.png)

**Krump (8.0–9.2 s)**

![krump](figures/strip_krump.png)

**Ballet jazz (8.0–9.2 s)**

![ballet jazz](figures/strip_ballet_jazz.png)

Other genres: [break](figures/strip_break.png), [LA hip-hop](figures/strip_la_hiphop.png), [lock](figures/strip_lock.png).

The change shows up in the rhythm of the legs, the region the critic weights most. Each plot below shows leg speed relative to the pelvis over 6 s, with grey lines at the music beats (left), and its spectrum over the whole 20 s, with dashed lines at ½, 1 and 2 × the beat frequency (right).

- **LA hip-hop:** unguided, the legs move mostly at 1.3–1.6 Hz, which is not a multiple of the beat (2.0 Hz). Guided, a new sharp peak appears exactly at the beat frequency.
- **Krump:** the guide strengthens the half-beat peak (1.09 Hz). The off-tempo 1.6 Hz peak stays.
- **Lock:** 6.1 already had a peak at the beat (1.67 Hz); the guide makes it sharper.

![LA hip-hop legs](figures/legs_la_hiphop.png)

![krump legs](figures/legs_krump.png)

![lock legs](figures/legs_lock.png)

In the time traces, the guided peaks do not line up with the beat lines any better than the unguided ones. This is expected: the guide sets the tempo, not where the moves land (lock 0.026 in section 3).

## Next steps

1. ~~Render videos at eta 0.1 for the six reference dances.~~ Done (section 5). Watch them with sound to judge whether the tempo is visible; the numbers say the change is real but small.
2. Run music-fit at eta 0 with the current code (a matched baseline), and at eta 0.2 / 0.3 to see whether `tempo_acc` levels off at real's level, and at what cost.
3. If the videos show the tempo, exclude the head from the guide's gradient (zero the step on the face points) and look at what drives the pop FID_k rise.
4. Phase (lock) is a separate problem. A phase-aware critic would need beat timing that real dancers themselves follow only loosely (weak lock, 0.051).

## Files

- `ts-61-*.out`, `*__probe_tempo_stretch.json`: tempo-stretch probe.
- `tc-*.out`: critic training. The checkpoint `runs/tempo_critic/critic.pt` stays on NOTS.
- `mf-61-tg*.out`, `*__music_fit_val_tg*.json`: music fit at each eta.
- `ev-61-tg*.out`, `*__eval_test_feet2_raw_genre_tg*.json`: test evaluation at each eta.
- `figures/strip_*.png`: filmstrips (real, 6.1, 6.1 + guidance 0.1). `figures/legs_*.png`: leg speed and its spectrum, drawn by `plot_legs.py` (paper Fig. 6).
