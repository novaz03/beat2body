"""Leg speed and its spectrum: real dancer, 6.1 and 6.1 + tempo guidance (figures/legs_<genre>.png; paper Fig. 6).

Needs the 20 s test dances of 6.1 without and with guidance, written by `report` into the run folder:

    R=runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635
    python -m beat2body report $R --split test --progress-clips 0 --tag ref
    python -m beat2body report $R --split test --progress-clips 0 --tag tg0.1 \
        --tempo-guide 0.1 --tempo-critic runs/tempo_critic/critic.pt
    python reports/2026-12-06_tempo_guide/plot_legs.py [--run $R]

Leg speed = mean speed of knees and ankles relative to the pelvis, smoothed (sigma 2 frames) and detrended
(minus a sigma-10 smooth), normalized to unit std. Left: 5-11 s with the music beats; right: the spectrum over the
whole dance, with dashed lines at 1/2, 1 and 2 times the beat frequency.
"""
import argparse
import os

import matplotlib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from beat2body import paths  # noqa: E402
from beat2body.data import video_motion  # noqa: E402
from beat2body.model.diffusion import absolute_joints  # noqa: E402

RUN = "runs/beat2body-diffusion-v61-ca5ef8bf-2026-11-23-15-11-29-635"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
LEGS = [13, 14, 15, 16]                                     # COCO-17 knees and ankles
VIDEOS = [("krump", "gKR_sFM_c01_d28_mKR5_ch06"), ("la_hiphop", "gLH_sFM_c01_d16_mLH4_ch05"),
          ("lock", "gLO_sFM_c01_d13_mLO2_ch03")]
COLORS = {"real dancer": "#2a8a3e", "6.1": "#1f5fbf", "6.1 + tempo guidance 0.1": "#c0392b"}


def leg_speed(m):
    j = absolute_joints(torch.from_numpy(m)).numpy()
    rel = j - j[:, [11, 12]].mean(1, keepdims=True)
    s = np.linalg.norm(np.diff(rel[:, LEGS], axis=0), axis=-1).mean(1)
    s = gaussian_filter1d(s, 2)
    s = s - gaussian_filter1d(s, 10)
    return s / s.std()


def plot(run, cat, vid, out):
    f = f"dance_{cat}_{vid}.npz"
    m = {"6.1": np.load(f"{run}/report_ref/{f}")["motion"],
         "6.1 + tempo guidance 0.1": np.load(f"{run}/report_tg0.1/{f}")["motion"]}
    m = {"real dancer": video_motion("dwpose", cat, vid, "dancer")[0][:len(m["6.1"])], **m}
    b = np.load(paths.feature_path("beats", vid))
    fb = 30 / float(np.median(np.diff(b)))                  # beat frequency (Hz)
    fig, axs = plt.subplots(3, 2, figsize=(12, 6.5), gridspec_kw={"width_ratios": [2.2, 1]}, sharex="col")
    t0, t1 = 150, 330
    for r, (k, mm) in enumerate(m.items()):
        s = leg_speed(mm)
        t = np.arange(len(s)) / 30
        ax = axs[r, 0]
        for x in b[(b >= t0) & (b < t1)]:
            ax.axvline(x / 30, color="#bbbbbb", lw=1, zorder=0)
        ax.plot(t[t0:t1], s[t0:t1], color=COLORS[k], lw=1.8)
        ax.set_title(k, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([])
        ax = axs[r, 1]
        F = np.fft.rfftfreq(len(s), 1 / 30)
        S = np.abs(np.fft.rfft(s)) ** 2
        S = S / S[F > 0.3].sum()
        sel = (F > 0.3) & (F < 6)
        for h in (0.5, 1, 2):
            ax.axvline(h * fb, color="#bbbbbb", lw=1, ls="--", zorder=0)
        ax.plot(F[sel], gaussian_filter1d(S, 1)[sel], color=COLORS[k], lw=1.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([])
    axs[-1, 0].set_xlabel("time (s); grey lines = music beats")
    axs[-1, 1].set_xlabel(f"Hz; dashed = ½, 1, 2 × beat ({fb:.2f} Hz)")
    fig.supylabel("leg speed (normalized)")
    fig.suptitle(f"{cat}: leg speed relative to the pelvis, 5–11 s (left) and its spectrum over 20 s (right)",
                 fontsize=11)
    fig.tight_layout()
    path = os.path.join(out, f"legs_{cat}.png")
    fig.savefig(path, dpi=105)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=RUN)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    for cat, vid in VIDEOS:
        plot(a.run, cat, vid, a.out)
