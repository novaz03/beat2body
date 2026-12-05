"""Poster figures at their printed size (one column of the 122 x 91 cm poster is about 13.4 in wide), with text of
24-28 pt so it reads from 2 m. Run from the repo root:

    python reports/poster/make_figures.py

Inputs (all local): the guidance probe of run 2.1b, reports/2026-12-01_report/test_metrics.csv, and the proposal's
pose figure (re-titled) and the 6.1 comparison video (krump). Outputs: reports/poster/figures/{guidance_sweep,
results_runs,pipeline_pose,filmstrip}.png, the diagram icons and figures/architecture.{pdf,png} (Figure 2, compiled
from the TikZ source figures/architecture.tex with lualatex).
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "reports", "poster", "figures")
COL_W = 13.4  # inches: printed column width, so the figure is included at scale ~1
BLUE, ORANGE, GREEN, GREY, INK, INK2, GRID = "#0072B2", "#E69F00", "#009E73", "#7f7f7f", "#111111", "#444444", "#dddddd"

plt.rcParams.update({
    "font.size": 24, "axes.titlesize": 26, "axes.labelsize": 24, "xtick.labelsize": 22, "ytick.labelsize": 22,
    "legend.fontsize": 22, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.2, "axes.axisbelow": True,
    "lines.linewidth": 4, "lines.markersize": 12, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def guidance():
    p = json.load(open(os.path.join(ROOT, "runs", "beat2body-diffusion-c-small-co-best-so-far", "probe_guidance.json")))
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 5.6))
    series = (("music", BLUE, "music weight varies"), ("genre", ORANGE, "genre weight varies"))
    for vary, color, label in series:
        rows = [r for r in p["rows"] if r["vary"] == vary]
        w = [r["w_music" if vary == "music" else "w_genre"] for r in rows]
        for ax, key in zip(axes, ("genre_acc", "music_resp", "FID_k")):
            ax.plot(w, [r[key] for r in rows], color=color, marker="o", label=label)
    axes[0].axhline(p["real_genre_acc"], color=GREY, lw=2.5, ls="--")
    axes[0].text(4, p["real_genre_acc"] + 0.012, "real dances", color=INK2, ha="right", va="bottom", fontsize=22)
    axes[0].set_ylim(0.05, 0.66)
    best = next(r for r in p["rows"] if r["vary"] == "music" and r["w_music"] == 1.0)
    for ax, key in zip(axes, ("genre_acc", "music_resp", "FID_k")):
        ax.scatter([1.0], [best[key]], s=500, facecolor="none", edgecolor=INK, lw=2.5, zorder=5)
    axes[0].set_title("Genre accuracy")
    axes[1].set_title("Track response")
    axes[2].set_title("FID$_k$")
    for ax in axes:
        ax.set_xlabel("guidance weight")
        ax.set_xticks([0, 1, 2, 3, 4])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5)
    fig.savefig(os.path.join(OUT, "guidance_sweep.png"), dpi=200)
    plt.close(fig)


def results_runs():
    rows = {r["label"]: r for r in csv.DictReader(open(os.path.join(ROOT, "reports", "2026-12-01_report",
                                                                    "test_metrics.csv")))}
    runs = ["Model A", "2.2", "2.1b.1", "4.1", "4.4b", "6.1"]
    names = ["A", "EDGE", "2.1b.1", "4.1", "4.4b", "6.1"]
    ref = json.load(open(os.path.join(ROOT, "reports", "2026-12-01_report", "results.json")))["6.1"]
    real_train = next(r for r in ref["rows"] if r["name"].startswith("Real (train"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 6.2), gridspec_kw={"width_ratios": [1.9, 1]})
    x = range(len(runs))
    wd = 0.38
    fk = [float(rows[r]["FID_k"]) for r in runs]
    fp = [float(rows[r]["FID_p"]) for r in runs]
    a.bar([i - wd / 2 for i in x], fk, wd, color=BLUE, label="FID$_k$")
    a.bar([i + wd / 2 for i in x], fp, wd, color=ORANGE, label="FID$_p$")
    a.axhline(real_train["FID_k"], color=BLUE, lw=2.5, ls="--")
    a.axhline(real_train["FID_p"], color=ORANGE, lw=2.5, ls="--")
    a.set_xticks(list(x), names)
    a.set_title("Realism (lower better)")
    a.plot([], [], color=GREY, lw=2.5, ls="--", label="real dance")
    a.legend(loc="upper right", ncol=1)
    a.set_ylim(0, 50)
    sp = [float(rows[r]["speed"]) for r in runs]
    b.bar(list(x), sp, 0.7, color=[GREEN if r == "6.1" else GREY for r in runs])
    b.axhline(real_train["speed"], color=INK2, lw=2.5, ls="--")
    b.text(-0.4, real_train["speed"] + 0.03, "real", ha="left", va="bottom", fontsize=22, color=INK2)
    b.set_xticks(list(x), names, rotation=45, ha="right", rotation_mode="anchor")
    b.set_title("Speed")
    b.set_ylim(0, 1.45)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, "results_runs.png"), dpi=200)
    plt.close(fig)


def pipeline_pose():
    """The proposal's three panels (frame, DWPose keypoints, cleaned skeleton) with large titles."""
    img = plt.imread(os.path.join(ROOT, "reports", "proposal", "fig1_pose.png"))
    h, w = img.shape[:2]
    # panel bounds in the source image (below its small titles)
    bounds = [(0.020, 0.336), (0.347, 0.663), (0.672, 0.988)]
    top, bottom = int(0.135 * h), int(0.985 * h)
    titles = ["Video frame", "Pose estimator", "Cleaned skeleton"]
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 3.7))
    for ax, (l, r), t in zip(axes, bounds, titles):
        ax.imshow(img[top:bottom, int(l * w):int(r * w)])
        ax.set_title(t, loc="center", fontsize=26)
        ax.axis("off")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(OUT, "pipeline_pose.png"), dpi=200)
    plt.close(fig)


def filmstrip(genre="krump", seconds=(2, 5, 8, 11, 14, 17)):
    """Frames of the comparison video (real dancer | 6.1 | 6.2 | 6.3, 300 px panels): real above, 6.1 below."""
    import glob

    import cv2
    video = glob.glob(os.path.join(ROOT, "reports", "2026-11-23_v6", "videos", f"compare_61_62_63_{genre}_*.mp4"))[0]
    cap = cv2.VideoCapture(video)
    fig, axes = plt.subplots(2, len(seconds), figsize=(COL_W, 4.6))
    for j, s in enumerate(seconds):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * 30))
        ok, f = cap.read()
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        for i, x0 in enumerate((0, 300)):  # real dancer, 6.1
            ax = axes[i, j]
            ax.imshow(f[34:292, x0 + 8:x0 + 292])  # drop the panel label and the beat-flash border
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 1:
                ax.set_xlabel(f"{s} s", fontsize=22)
    axes[0, 0].set_ylabel("real", fontsize=24, fontweight="bold")
    axes[1, 0].set_ylabel("6.1", fontsize=24, fontweight="bold")
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    fig.savefig(os.path.join(OUT, "filmstrip.png"), dpi=200)
    plt.close(fig)


def arch_icons(video_id="gKR_sFM_c01_d29_mKR1_ch09", frame=1151, sigma=0.25, seed=3):
    """Input / output pictures of the architecture diagram (figures/architecture.tex), from a real training video
    (krump, gKR_sFM_c01_d29_mKR1_ch09, frame 1151 at 30 fps = frame 131 of training window 1197):
    icon_clean = the cleaned training skeleton drawn on its video frame; icon_noisy = the same joints with Gaussian
    noise of std `sigma` (in torso-length units, as the diffusion noise is added to the normalised joints), drawn on
    the same frame in the same crop. Plus a music waveform with beat ticks. Needs the local data (2d/raw_video,
    2d/keypoints)."""
    import cv2
    import numpy as np

    from beat2body.video import draw_skeleton
    genre = "krump"
    with np.load(os.path.join(ROOT, "2d", "keypoints", "dwpose", genre, video_id + ".npz")) as d:
        norm, scale, pelvis = d["keypoints"][frame], float(d["scale"]), d["pelvis"][frame]
    clean = norm * scale + pelvis                                                    # back to video pixels
    noise = np.random.default_rng(seed).normal(0, sigma, norm.shape)
    noisy_pts = (norm + noise) * scale + pelvis
    cap = cv2.VideoCapture(os.path.join(ROOT, "2d", "raw_video", genre, video_id + ".mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(frame * cap.get(cv2.CAP_PROP_FPS) / 30)))
    ok, img = cap.read()
    assert ok
    pts = np.concatenate([noisy_pts, clean])
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + 70
    box = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    crop = lambda a: a[box[1]:box[3], box[0]:box[2]]
    green = (60, 220, 90)                                   # BGR
    noisy = img.copy()
    draw_skeleton(noisy, noisy_pts, color=green, thickness=7, radius=8)
    cv2.imwrite(os.path.join(OUT, "icon_noisy.png"), crop(noisy))
    clean_img = img.copy()                                  # same frame, cleaned skeleton
    draw_skeleton(clean_img, clean, color=green, thickness=7, radius=8)
    cv2.imwrite(os.path.join(OUT, "icon_clean.png"), crop(clean_img))
    t = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(2.6, 1.4))
    ax.plot(t, np.sin(2 * np.pi * 11 * t) * (0.35 + 0.65 * np.abs(np.sin(2 * np.pi * 2 * t))), color="#2a9d8f", lw=3)
    for b in np.arange(0.05, 1, 0.225):
        ax.plot([b, b], [-1.45, -1.2], color="#D55E00", lw=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.5, 1.1)
    ax.axis("off")
    fig.savefig(os.path.join(OUT, "icon_music.png"), dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def architecture():
    """Figure 2: compile the TikZ diagram (figures/architecture.tex, via architecture_standalone.tex) to a cropped
    figures/architecture.pdf, which the poster includes as an image; plus a PNG preview (macOS sips). Needs lualatex
    and the icons from arch_icons()."""
    import shutil
    import subprocess
    poster = os.path.dirname(OUT)
    cmd = ["lualatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory=figures",
           "-jobname=architecture", "figures/architecture_standalone.tex"]
    r = subprocess.run(cmd, cwd=poster, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("lualatex failed:\n" + r.stdout[-3000:])
    for ext in ("aux", "log"):
        p = os.path.join(OUT, "architecture." + ext)
        if os.path.exists(p):
            os.remove(p)
    if shutil.which("sips"):
        subprocess.run(["sips", "-s", "format", "png", "--resampleWidth", "3000", os.path.join(OUT, "architecture.pdf"),
                        "--out", os.path.join(OUT, "architecture.png")], check=True, capture_output=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    arch_icons()
    architecture()
    guidance()
    results_runs()
    pipeline_pose()
    filmstrip()
    print("wrote", OUT)
