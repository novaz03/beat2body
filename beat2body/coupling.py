"""Music-motion coupling: Beat-Phase Locking (BPL) and Intensity-Motion Coupling (IMC), after Patro & Li,
"Beyond Beat Alignment" (MMC-Dance, arXiv 2612.01167), adapted to 2D keypoints.

    python -m beat2body coupling real [--min-seconds 16] [--out reports/.../coupling_real.json]
    python -m beat2body coupling report runs/<run>/report runs/<run2>/report_ref ... [--out ...]

Both use the whole-body quantity of motion q_t = mean joint displacement per frame (absolute 2D joints).
--joints body+head (default) uses the 12 body joints plus one head point (the mean of the 5 face points), close
to SMPL's single head joint; `all` uses the 17 keypoints as they are (the face then counts 5 times).

BPL: band-pass q at the music's beat frequency f_b (zero-phase FFT, total bandwidth 0.15 f_b), take its
Hilbert phase, and measure how constant its difference to the musical beat phase is (|circular mean|) over the
clip minus 4 s at each end. Offset-invariant: a dancer moving consistently off the beat scores as high as one
moving on it. band = share of q's variance inside the beat band (a high BPL with a tiny band is a weak rhythm).

IMC: Pearson correlation at zero lag between q and the audio RMS envelope (15,360 Hz mono, 2,048-sample
windows, 512 hop = 30 fps), both Gaussian-smoothed with sigma = 15 frames.

`real` checks the measures on real dance (all splits; no model involved). For each long video it compares the
dancer's own music with three mismatched songs:
  * BPL, same tempo: other songs at the same tempo (or half / double), grid rescaled to the own interval
    (the paper's protocol). AIST beat grids are perfectly regular, so this grid equals the own grid up to an
    offset, and BPL ignores offsets: the difference is ~0 by construction. Printed as a check.
  * BPL, other tempo: the three songs of nearest different tempo, not rescaled (a tempo test).
  * IMC and BAS: the three songs of nearest tempo (same tempo allowed).
Differences are averaged within each song, then over songs; 95% bootstrap interval and one-sided sign-flip p
over songs.

`report` scores the long dances of `report` folders (dance_*.npz, generated from frame 0 of the video's music)
with their own and mismatched music, next to the real dancer of the same video.
"""
import glob
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert

from beat2body import aist, paths

DOC = __doc__
FPS = 30
SR = 15360
FACE = slice(0, 5)
BODY = slice(5, 17)


def add_args(p):
    p.add_argument("mode", choices=("real", "report"))
    p.add_argument("dirs", nargs="*", help="report folders (mode report)")
    p.add_argument("--tool", default="dwpose")
    p.add_argument("--joints", default="body+head", choices=("body+head", "all", "body"))
    p.add_argument("--min-seconds", type=float, default=16.0, help="real: videos at least this long")
    p.add_argument("--trim", type=float, default=4.0, help="BPL: seconds dropped at each end")
    p.add_argument("--n-mismatch", type=int, default=3)
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write the results as JSON")


# ---------------------------------------------------------------------------
# measures
# ---------------------------------------------------------------------------
def points(j, joints="body+head"):
    """(T, 17, 2) -> (T, P, 2) points entering the quantity of motion."""
    if joints == "all":
        return j
    body = j[:, BODY]
    if joints == "body":
        return body
    return np.concatenate([j[:, FACE].mean(1, keepdims=True), body], 1)


def qom(j, joints="body+head"):
    """Mean joint displacement per frame, (T,) (the last displacement repeated)."""
    p = points(np.asarray(j, np.float64), joints)
    q = np.linalg.norm(np.diff(p, axis=0), axis=-1).mean(1)
    return np.append(q, q[-1])


def beat_interval(beats):
    """Mean beat interval (frames), by regressing beat times on their index."""
    b = np.sort(np.asarray(beats, np.float64))
    return float(np.polyfit(np.arange(len(b)), b, 1)[0])


def music_phase(T, beats, interval):
    """Musical beat phase (radians) for frames 0..T-1: 0 at the first beat, +2 pi per beat, linear between beats,
    extrapolated with the fitted interval outside the first and last beats."""
    b = np.sort(np.asarray(beats, np.float64))
    t = np.arange(T, dtype=np.float64)
    ph = np.interp(t, b, 2 * np.pi * np.arange(len(b)))
    ph[t < b[0]] = 2 * np.pi * (t[t < b[0]] - b[0]) / interval
    ph[t > b[-1]] = 2 * np.pi * (len(b) - 1 + (t[t > b[-1]] - b[-1]) / interval)
    return ph


def band_pass(x, f0, rel_bw=0.15, fps=FPS):
    """Zero-phase FFT band-pass keeping |f - f0| <= rel_bw * f0 / 2."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fps)
    X[np.abs(f - f0) > rel_bw * f0 / 2] = 0
    return np.fft.irfft(X, len(x))


def bpl(q, beats, trim=4.0, filter_interval=None, fps=FPS):
    """Beat-Phase Locking of q against a beat grid, and the beat-band share of q's variance (both over the
    trimmed window). filter_interval: the interval (frames) the band-pass is centred on; default the grid's own
    (the paper keeps the filter at the original music's tempo when scoring a mismatched grid)."""
    b = np.sort(np.asarray(beats, np.float64))
    if len(b) < 3:
        return float("nan"), float("nan")
    I = beat_interval(b)
    fI = filter_interval or I
    x = q - q.mean()
    qb = band_pass(x, fps / fI)
    phi = np.angle(hilbert(qb))
    theta = music_phase(len(q), b, I)
    n = int(round(trim * fps))
    sl = slice(n, len(q) - n)
    if sl.stop - sl.start < 2 * fI:
        return float("nan"), float("nan")
    score = float(np.abs(np.exp(1j * (phi[sl] - theta[sl])).mean()))
    band = float(qb[sl].var() / max(x[sl].var(), 1e-30))
    return score, band


def imc(q, rms, sigma=15):
    """Zero-lag Pearson correlation between smoothed q and smoothed audio RMS."""
    T = min(len(q), len(rms))
    a = gaussian_filter1d(np.asarray(q[:T], np.float64), sigma, mode="reflect")
    r = gaussian_filter1d(np.asarray(rms[:T], np.float64), sigma, mode="reflect")
    if a.std() < 1e-12 or r.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, r)[0, 1])


def bas(j, beats):
    from beat2body.evaluate import bas as _bas
    b = np.asarray(beats, np.float64)
    return _bas(np.asarray(j), b[b < len(j) - 1])


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------
def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def audio_file(category, video_id):
    wav = paths.audio_path(category, video_id)
    if os.path.exists(wav):
        return wav
    raw = sorted(glob.glob(os.path.join(paths.raw_video_dir(), category, video_id + ".*")))
    return raw[0] if raw else None


_RMS = {}


def rms_envelope(category, video_id):
    """Linear RMS envelope at 30 fps of the video's music (mono, 15,360 Hz, 2,048 window, 512 hop)."""
    if video_id not in _RMS:
        import librosa
        src = audio_file(category, video_id)
        if src is None:
            raise FileNotFoundError(f"no audio for {video_id}")
        raw = subprocess.run([_ffmpeg(), "-v", "error", "-i", src, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                             check=True, capture_output=True).stdout
        y = np.frombuffer(raw, np.float32)
        _RMS[video_id] = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0].astype(np.float64)
    return _RMS[video_id]


def beats_of(video_id):
    return np.load(paths.feature_path("beats", video_id)).astype(np.float64)


# ---------------------------------------------------------------------------
# mismatched music
# ---------------------------------------------------------------------------
def _song(video_id):
    return aist.music_id(video_id)


def _tempo_ratio(i1, i2):
    """Distance between two beat intervals allowing half / double tempo (0 = same tempo)."""
    r = abs(np.log2(i1 / i2))
    return min(r, abs(r - 1))


def mismatches(video_id, songs, intervals, n, same_tempo):
    """Up to n other songs: same_tempo=True -> tempo-matched (half / double allowed); False -> the nearest
    songs whose tempo differs (also excluding half / double)."""
    own = _song(video_id)
    I = intervals[own]
    cands = [(round(_tempo_ratio(I, intervals[s]), 4), s) for s in songs if s != own]
    if same_tempo:
        cands = sorted(cands)
    else:
        cands = sorted(c for c in cands if c[0] > 0.02)
    return [s for _, s in cands[:n]]


def _rescale(beats, interval):
    """The grid with its mean interval set to `interval`, starting at the same first beat."""
    b = np.sort(beats)
    return b[0] + (b - b[0]) * interval / beat_interval(b)


def score_against(j, q, video_id, rep, intervals, args, cat_of):
    """Scores of one dance against its own music and mismatched songs. rep: song -> a video with that music."""
    songs = sorted(rep)
    own_b = beats_of(video_id)
    own_I = beat_interval(own_b)
    T = len(q)
    out = {}
    out["bpl"], out["band"] = bpl(q, own_b[own_b < T], args.trim)
    out["imc"] = imc(q, rms_envelope(cat_of[video_id], video_id))
    out["bas"] = bas(j, own_b)
    same = mismatches(video_id, songs, intervals, args.n_mismatch, True)
    other = mismatches(video_id, songs, intervals, args.n_mismatch, False)
    bs, bo, im, ba = [], [], [], []
    for s in same:
        v = rep[s]
        b = beats_of(v)
        b = _rescale(b, own_I)
        bs.append(bpl(q, b[b < T], args.trim)[0])
        im.append(imc(q, rms_envelope(cat_of[v], v)))
        ba.append(bas(j, beats_of(v)))
    for s in other:
        b = beats_of(rep[s])
        bo.append(bpl(q, b[b < T], args.trim, filter_interval=own_I)[0])
    out.update(bpl_same_tempo=float(np.nanmean(bs)), bpl_other_tempo=float(np.nanmean(bo)),
               imc_mismatch=float(np.nanmean(im)), bas_mismatch=float(np.nanmean(ba)),
               mismatch_same=same, mismatch_other=other)
    return out


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def song_test(rows, key_own, key_mis, boot=10000, seed=0):
    """Own - mismatched, averaged within songs then over songs; bootstrap 95% CI and one-sided sign-flip p."""
    by = defaultdict(list)
    for r in rows:
        d = r[key_own] - r[key_mis]
        if np.isfinite(d):
            by[r["song"]].append(d)
    d = np.array([np.mean(v) for v in by.values()])
    if len(d) == 0:
        return {}
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (boot, len(d)))].mean(1)
    flips = (rng.integers(0, 2, (boot, len(d))) * 2 - 1) * np.abs(d)
    p = float(((flips.mean(1) >= d.mean()).sum() + 1) / (boot + 1))
    own = np.mean([np.mean([r[key_own] for r in rows if r["song"] == s and np.isfinite(r[key_own])]) for s in by])
    return {"own": float(own), "mismatched": float(own - d.mean()), "delta": float(d.mean()),
            "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))], "p": p, "songs": len(d)}


# ---------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------
def _videos(tool, min_frames):
    from beat2body.data import load_meta
    length, cat = defaultdict(int), {}
    for s in ("train", "val", "test"):
        for r in load_meta(tool, s):
            length[r["video_id"]] = max(length[r["video_id"]], int(r["end_frame"]))
            cat[r["video_id"]] = r["category"]
    return {v: n for v, n in length.items() if n >= min_frames}, cat


def _song_reps(videos, cat):
    """song -> the longest video with that music that has audio."""
    rep = {}
    for v, n in sorted(videos.items(), key=lambda kv: -kv[1]):
        s = _song(v)
        if s and s not in rep and audio_file(cat[v], v):
            rep[s] = v
    return rep


def _abs(motion):
    from beat2body.model.diffusion import absolute_joints
    return absolute_joints(torch.from_numpy(np.asarray(motion, np.float32))).numpy()


def run_real(args):
    from beat2body.data import video_motion
    videos, cat = _videos(args.tool, int(args.min_seconds * FPS))
    rep = _song_reps(videos, cat)
    intervals = {s: beat_interval(beats_of(v)) for s, v in rep.items()}
    rows = []
    for i, (v, n) in enumerate(sorted(videos.items())):
        if _song(v) not in rep:
            continue
        m, valid, _ = video_motion(args.tool, cat[v], v, "dancer")
        j = _abs(m)
        q = qom(j, args.joints)
        r = score_against(j, q, v, rep, intervals, args, cat)
        r.update(video=v, song=_song(v), genre=cat[v], seconds=round(n / FPS, 1))
        rows.append(r)
        if (i + 1) % 25 == 0:
            print(f"[coupling] {i + 1}/{len(videos)} videos", flush=True)
    summary = {
        "BPL, same-tempo mismatch (rescaled; ~0 by construction on AIST)": song_test(rows, "bpl", "bpl_same_tempo", args.boot, args.seed),
        "BPL, other-tempo mismatch": song_test(rows, "bpl", "bpl_other_tempo", args.boot, args.seed),
        "IMC": song_test(rows, "imc", "imc_mismatch", args.boot, args.seed),
        "BAS": song_test(rows, "bas", "bas_mismatch", args.boot, args.seed),
    }
    print(f"\nReal dance, {len(rows)} videos >= {args.min_seconds:.0f} s, {len(rep)} songs, joints {args.joints}")
    _print_summary(summary)
    print(f"beat-band share of motion variance: median {np.nanmedian([r['band'] for r in rows]):.3f}")
    _write(args, {"mode": "real", "joints": args.joints, "summary": summary, "rows": rows})


def run_report(args):
    from beat2body.data import video_motion
    videos, cat = _videos(args.tool, 0)
    rep = _song_reps(videos, cat)
    intervals = {s: beat_interval(beats_of(v)) for s, v in rep.items()}
    rows = []
    real_done = set()
    for d in args.dirs:
        label = os.path.relpath(d)
        for f in sorted(glob.glob(os.path.join(d, "dance_*.npz"))):
            v = re.search(r"(g[A-Z]{2}_s\w+?_c\d+_d\d+_m[A-Z]{2}\d_ch\d+)", os.path.basename(f)).group(1)
            gen = np.load(f)["motion"]
            jobs = [(label, gen)]
            if v not in real_done:
                jobs.append(("real dancer", video_motion(args.tool, cat[v], v, "dancer")[0][:len(gen)]))
                real_done.add(v)
            for name, m in jobs:
                j = _abs(m)
                r = score_against(j, qom(j, args.joints), v, rep, intervals, args, cat)
                r.update(source=name, video=v, song=_song(v), genre=cat[v])
                rows.append(r)
    keys = ("bpl", "bpl_other_tempo", "band", "imc", "imc_mismatch", "bas", "bas_mismatch")
    print(f"\nLong dances, joints {args.joints} (mean over videos)")
    print(f"{'source':58s} " + " ".join(f"{k:>10s}" for k in ("BPL", "BPL other", "band", "IMC", "IMC mis", "BAS", "BAS mis")))
    for src in dict.fromkeys(r["source"] for r in rows):
        rs = [r for r in rows if r["source"] == src]
        print(f"{src[-58:]:58s} " + " ".join(f"{np.nanmean([r[k] for r in rs]):10.3f}" for k in keys)
              + f"   ({len(rs)} videos)")
    _write(args, {"mode": "report", "joints": args.joints, "rows": rows})


def _print_summary(summary):
    print(f"{'':64s} {'own':>7s} {'mismatch':>9s} {'delta':>7s} {'95% CI':>18s} {'p':>7s}")
    for k, s in summary.items():
        if s:
            print(f"{k:64s} {s['own']:7.3f} {s['mismatched']:9.3f} {s['delta']:+7.3f} "
                  f"[{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] {s['p']:7.4f}")


def _write(args, obj):
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(obj, f, indent=1, default=float)
        print(f"wrote {args.out}")


def run(args):
    if args.mode == "real":
        run_real(args)
    else:
        if not args.dirs:
            raise SystemExit("coupling report: give one or more report folders")
        run_report(args)
