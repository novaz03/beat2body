"""Controlled probes of a trained diffusion model: does the motion follow the conditions?

    python -m beat2body probe guidance --checkpoint runs/<job>/model.pt      # separate music / genre guidance
    python -m beat2body probe beat-shift --checkpoint runs/<job>/model.pt    # shifted beat grid
    python -m beat2body probe tempo-stretch --checkpoint runs/<job>/model.pt # music played faster / slower

Both use fixed val windows (default: the advanced dances, 64 windows spread over the split) and the same
initial noise for every variant (fixed seed), so differences between rows come from the conditions alone.

guidance   Sweeps the separate guidance weights x0 = uncond + w_genre (genre_only - uncond)
           + w_music (joint - genre_only), one weight at a time around --base (equal weights = the
           single-weight guidance used so far). Per setting:
             music_resp  how much the motion changes when the track is swapped (another window's music,
                         same genre): mean joint distance, torso lengths; higher = follows the music more
             genre_resp  the same when another genre is requested on the same music
             genre_acc   a nearest-centroid genre classifier (kinetic + pose features of the real train
                         windows) applied to the generated windows: share classified as the requested genre;
                         genre_acc_swap: the same after requesting the other genre. Its accuracy on the real
                         val windows is printed as the reference
             lock        beat locking: resultant length of the motion accents' beat phases (0 = no relation
                         to the beat, 1 = every accent at the same phase)
             FID_k, BeatPow, speed   as in `evaluate`
guidance with --base-music / --base-genre sweeps around other centres.

beat-shift Moves the beat grid by a fraction of a beat (the beat phase and EDGE's beat one-hot; the rest of the
           music unchanged; same tempo, genre and seed) and measures where the motion accents (local minima
           of the smoothed joint speed, as in BAS) fall relative to the ORIGINAL grid. A model that follows
           the grid moves its accents by the same fraction: follow = measured shift / applied shift (1 = fully,
           0 = ignores the beat features), with a bootstrap standard error over windows. BeatPow is reported
           alongside, so more movement alone does not count as better timing. Calibration rows: the beat lock of
           the real dances, of the real dances against randomly shifted grids (chance level) and of a jittered
           frozen pose; the accent detector is the BAS one, which a jittered frozen pose can fool, so read a
           model's lock against these.

tempo-stretch  Plays each window's music faster or slower (factor f: f > 1 = faster, the beat period becomes P / f)
           by resampling the music input in time, same genre and seed, and asks whether the motion's period moves
           with it. --stretch all: every music feature; --stretch beats: only the beat inputs (EDGE's beat one-hot
           and the beat phase), the rest of the music unchanged. Period fit S(p) = mean autocorrelation of the
           motion's speed envelope at p and 2p (as music-fit's tempo_acc). Per factor:
             response   mean over windows of [S(P / f) - S(P)] for the stretched music, minus the same for the
                        unstretched music: > 0 = the period moved toward the new tempo
             follow     response / the response of the REAL dance time-stretched by f (a dancer who follows
                        perfectly): 1 = follows like real dance, 0 = ignores the tempo; bootstrap s.e. over windows
             moved      share of windows whose period fit moved toward the new tempo (0.5 = chance)
             speed      mean joint speed relative to the unstretched generation
"""
import json
import os

import numpy as np
import torch

from beat2body.data import DanceClips, music_input, normalize_audio
from beat2body.evaluate import (
    SUBSETS,
    beat_power,
    frechet,
    kinematic_beats,
    kinetic_features,
    mean_speed,
    pose_features,
    windows,
)
from beat2body.model.diffusion import absolute_joints

DOC = __doc__
EDGE_BEAT_COL = 34          # EDGE features: envelope 1, MFCC 20, chroma 12, onset peaks 1, beat one-hot 1


def add_args(p):
    sub = p.add_subparsers(dest="probe", required=True)
    for name in ("guidance", "beat-shift", "tempo-stretch"):
        sp = sub.add_parser(name)
        sp.add_argument("--checkpoint", required=True)
        sp.add_argument("--subset", choices=list(SUBSETS), default="advanced")
        sp.add_argument("--windows", type=int, default=64, help="val windows, spread over the split")
        sp.add_argument("--steps", type=int, default=50)
        sp.add_argument("--eta", type=float, default=1.0)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--batch-size", type=int, default=64)
        sp.add_argument("--device", default="auto")
        sp.add_argument("--tag", default="")
        if name == "guidance":
            sp.add_argument("--weights", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0, 4.0],
                            help="values for the weight being varied")
            sp.add_argument("--base-genre", type=float, default=None, help="default: the trained guidance")
            sp.add_argument("--base-music", type=float, default=None, help="default: the trained guidance")
        elif name == "beat-shift":
            sp.add_argument("--shifts", type=float, nargs="+", default=[0.25, 0.5], help="beats")
            sp.add_argument("--guidance", type=float, default=None)
            sp.add_argument("--music-guidance", type=float, default=None)
        else:
            sp.add_argument("--factors", type=float, nargs="+", default=[0.8, 1.25],
                            help="playback speeds of the music (> 1 = faster)")
            sp.add_argument("--stretch", choices=("all", "beats"), nargs="+", default=["all", "beats"],
                            help="all music features, or only the beat inputs")
            sp.add_argument("--guidance", type=float, default=None)
            sp.add_argument("--music-guidance", type=float, default=None)


# ---------------------------------------------------------------------------
def beat_phases(frames, beats):
    """Phase in [0, 1) within the beat grid of each frame (NaN outside the grid)."""
    b = np.sort(np.asarray(beats, np.float64))
    t = np.asarray(frames, np.float64)
    out = np.full(len(t), np.nan)
    if len(b) < 2:
        return out
    i = np.clip(np.searchsorted(b, t, side="right") - 1, 0, len(b) - 2)
    ph = (t - b[i]) / (b[i + 1] - b[i])
    inside = (t >= b[0]) & (t <= b[-1])
    out[inside] = ph[inside]
    return out % 1.0


def accent_phases(j_windows, beats_list):
    """Per window: beat phases of the motion accents (local minima of the smoothed joint speed)."""
    out = [beat_phases(kinematic_beats(j), b) for j, b in zip(j_windows, beats_list)]
    return [p[~np.isnan(p)] for p in out]


def circular(phase_list, idx=None):
    """(angle in beats in [0, 1), resultant length) of the pooled phases of the windows idx (default all)."""
    ph = np.concatenate([phase_list[i] for i in (range(len(phase_list)) if idx is None else idx)] + [[]])
    if len(ph) == 0:
        return float("nan"), 0.0
    z = np.exp(2j * np.pi * ph).mean()
    return float((np.angle(z) / (2 * np.pi)) % 1.0), float(np.abs(z))


def accent_phase(j_windows, beats_list):
    """Circular mean of the accent phases over all windows -> (angle in beats in [0, 1), resultant length)."""
    return circular(accent_phases(j_windows, beats_list))


def wrap(x):
    """Phase difference in beats -> (-0.5, 0.5]."""
    return (x + 0.5) % 1.0 - 0.5


def pick_windows(ds, n):
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).round().astype(int)
    ds.rows = [ds.rows[i] for i in sorted(set(idx.tolist()))]
    return ds


def load(args):
    from beat2body.train import load_generator
    dev = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu") \
        if args.device == "auto" else args.device
    gen, bundle = load_generator(args.checkpoint, dev)
    cfg = bundle["config"]
    kw = dict(seq_len=cfg["seq_len"], feature_set=cfg["feature_set"], stats=bundle["audio_stats"], augment=False,
              scale_norm=cfg.get("scale_norm", "dataset"))

    def subset(ds):
        tag = SUBSETS[args.subset]
        if tag:
            ds.rows = [r for r in ds.rows if f"_{tag}_" in r["video_id"]]
        return ds
    val = pick_windows(subset(DanceClips(cfg["tool"], "val", **kw)), args.windows)
    return gen, bundle, cfg, val, kw, subset, dev


def generate(gen, audio, genre, args, guidance=None, music_guidance=None):
    """Same initial noise for every call (generator re-seeded per batch)."""
    out = []
    for s in range(0, len(audio), args.batch_size):
        g = torch.Generator(device=gen.device).manual_seed(args.seed + s)
        out.append(gen.generate(audio[s:s + args.batch_size], genre[s:s + args.batch_size], guidance=guidance,
                                music_guidance=music_guidance, steps=args.steps, eta=args.eta, generator=g).cpu())
    return torch.cat(out)


def save(args, result):
    name = f"probe_{args.probe.replace('-', '_')}" + (f"_{args.tag}" if args.tag else "") + ".json"
    path = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), name)
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
def run_guidance(args):
    gen, bundle, cfg, val, kw, subset, _ = load(args)
    real_m, audio, genre, beats = windows(val)
    n, n_genres = len(real_m), cfg["n_genres"]
    real = absolute_joints(real_m).numpy()
    # swapped music: another window of the same genre where possible (else any other window)
    rng = np.random.default_rng(0)
    perm = np.arange(n)
    for gidx in np.unique(genre.numpy()):
        members = np.flatnonzero(genre.numpy() == gidx)
        if len(members) > 1:
            perm[members] = np.roll(rng.permutation(members), 1)
    lonely = perm == np.arange(n)
    perm[lonely] = (np.flatnonzero(lonely) + n // 2) % n
    other_genre = (genre + 1 + torch.from_numpy(rng.integers(0, n_genres - 1, n))) % n_genres

    # nearest-centroid genre classifier on standardized kinetic + pose features of real train windows
    train_m, _, train_g, _ = windows(subset(DanceClips(cfg["tool"], "train", **kw)))
    tj = absolute_joints(train_m).numpy()
    tf = np.concatenate([kinetic_features(tj), pose_features(tj)], 1)
    mu, sd = tf.mean(0), tf.std(0) + 1e-8
    cents = np.stack([((tf - mu) / sd)[train_g.numpy() == k].mean(0) if (train_g.numpy() == k).any()
                      else np.full(tf.shape[1], np.inf) for k in range(n_genres)])

    def classify(j):
        f = (np.concatenate([kinetic_features(j), pose_features(j)], 1) - mu) / sd
        return np.linalg.norm(f[:, None] - cents[None], axis=-1).argmin(1)

    real_acc = float((classify(real) == genre.numpy()).mean())
    rk = kinetic_features(real)
    kz = (rk.mean(0), rk.std(0) + 1e-8)

    def dist(a, b):
        return float(np.linalg.norm(a - b, axis=-1).mean())

    g0 = cfg["guidance"]
    bg = g0 if args.base_genre is None else args.base_genre
    bm = g0 if args.base_music is None else args.base_music
    settings = [("music", bg, w) for w in args.weights] + [("genre", w, bm) for w in args.weights]
    rows = []
    print(f"{n} val windows ({args.subset}); nearest-centroid genre accuracy on the real windows: {real_acc:.2f}")
    cols = ["music_resp", "genre_resp", "genre_acc", "genre_acc_swap", "lock", "FID_k", "BeatPow", "speed"]
    print(f"{'vary':6s}{'w_genre':>8s}{'w_music':>8s}" + "".join(f"{c:>15s}" for c in cols))
    for vary, wg, wm in settings:
        base = absolute_joints(generate(gen, audio, genre, args, wg, wm)).numpy()
        swap_m = absolute_joints(generate(gen, audio[perm], genre, args, wg, wm)).numpy()
        swap_g = absolute_joints(generate(gen, audio, other_genre, args, wg, wm)).numpy()
        k = kinetic_features(base)
        row = {"vary": vary, "w_genre": wg, "w_music": wm,
               "music_resp": dist(base, swap_m), "genre_resp": dist(base, swap_g),
               "genre_acc": float((classify(base) == genre.numpy()).mean()),
               "genre_acc_swap": float((classify(swap_g) == other_genre.numpy()).mean()),
               "lock": accent_phase(base, beats)[1],
               "FID_k": frechet((k - kz[0]) / kz[1], (rk - kz[0]) / kz[1]),
               "BeatPow": beat_power(base) / beat_power(real), "speed": mean_speed(base) / mean_speed(real)}
        rows.append(row)
        print(f"{vary:6s}{wg:8.2f}{wm:8.2f}" + "".join(f"{row[c]:15.3f}" for c in cols), flush=True)
    real_lock = accent_phase(real, beats)[1]
    print(f"real: lock {real_lock:.3f}; responses are mean joint distances in torso lengths (same noise)")
    save(args, {"checkpoint": args.checkpoint, "subset": args.subset, "windows": n, "real_genre_acc": real_acc,
                "real_lock": real_lock, "rows": rows})


# ---------------------------------------------------------------------------
def shifted_cond(val, i, shift, cfg, stats):
    """Music input of window i with the beat grid moved by `shift` beats (phase + EDGE beat one-hot)."""
    r = val.rows[i]
    vid, s, L = r["video_id"], int(r["start_frame"]), val.seq_len
    b = val.music[vid]["beats"]
    period = float(np.median(np.diff(b))) if len(b) > 1 else 15.0
    nb = b + shift * period
    full = val.music[vid]["audio"] if shift == 0 else music_input(vid, cfg["feature_set"], stats, nb)
    cond = full[s:s + L].copy()
    if shift != 0 and cfg["feature_set"] == "edge":         # (music_input already moved the beat phase)
        onehot = np.zeros(len(full), np.float32)
        bi = np.round(nb).astype(int)
        onehot[bi[(bi >= 0) & (bi < len(full))]] = 1
        raw = np.zeros((len(full), len(stats["mean"])), np.float32)
        raw[:, EDGE_BEAT_COL] = onehot
        cond[:, EDGE_BEAT_COL] = normalize_audio(raw, stats)[s:s + L, EDGE_BEAT_COL]
    return torch.from_numpy(cond), b - s


def run_beat_shift(args):
    gen, bundle, cfg, val, _, _, _ = load(args)
    stats = bundle["audio_stats"]
    real_m, _, genre, _ = windows(val)
    n = len(real_m)
    real = absolute_joints(real_m).numpy()
    from beat2body.train import guidance_weights
    gw, mw = guidance_weights(args, cfg["guidance"])
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, n, n) for _ in range(200)]          # window resamples for the error bars
    grid = [shifted_cond(val, i, 0.0, cfg, stats)[1] for i in range(n)]
    period = [float(np.median(np.diff(b))) if len(b) > 1 else 15.0 for b in grid]

    # calibration: beat locking of real dances on their own grid vs on a randomly shifted grid (no relation:
    # the lock that chance alone gives with this many accents), and of a jittered frozen pose
    real_ph = accent_phases(real, grid)
    real_angle, real_lock = circular(real_ph)
    rand_lock = float(np.mean([circular(accent_phases(real, [b + rng.uniform(0, 1) * p for b, p in
                                                             zip(grid, period)]))[1] for _ in range(20)]))
    frozen = np.repeat(real.mean((0, 1), keepdims=True), n, 0).repeat(real.shape[1], 1)
    frozen = frozen + 1e-3 * rng.standard_normal(frozen.shape)
    frozen_lock = circular(accent_phases(frozen, grid))[1]
    print(f"{n} val windows ({args.subset}). Beat lock: real dance {real_lock:.3f} (accent phase {real_angle:.3f}),"
          f" real vs a random grid {rand_lock:.3f}, jittered frozen pose {frozen_lock:.3f}")
    print(f"{'shift':>7s}{'phase':>9s}{'moved':>9s}{'+/-':>7s}{'follow':>9s}{'lock':>8s}{'BeatPow':>9s}{'speed':>8s}")
    results, base_ph = [], None
    for shift in [0.0] + list(args.shifts):
        audio = torch.stack([shifted_cond(val, i, shift, cfg, stats)[0] for i in range(n)])
        j = absolute_joints(generate(gen, audio, genre, args, gw, mw)).numpy()
        ph = accent_phases(j, grid)                        # accents measured against the ORIGINAL grid
        angle, lock = circular(ph)
        if shift == 0.0:
            base_ph = ph
        moved = wrap(angle - circular(base_ph)[0])
        se = float(np.std([wrap(circular(ph, idx)[0] - circular(base_ph, idx)[0]) for idx in boot])) if shift else 0.0
        row = {"shift": shift, "phase": angle, "moved": moved, "moved_se": se,
               "follow": moved / shift if shift else None, "follow_se": se / shift if shift else None,
               "lock": lock, "BeatPow": beat_power(j) / beat_power(real), "speed": mean_speed(j) / mean_speed(real)}
        results.append(row)
        f = f"{row['follow']:9.2f}" if shift else f"{'':9s}"
        print(f"{shift:7.2f}{angle:9.3f}{moved:9.3f}{se:7.3f}{f}{lock:8.3f}{row['BeatPow']:9.3f}{row['speed']:8.3f}",
              flush=True)
    print("phase / moved: accent phase vs the original grid, beats (+/-: bootstrap s.e. over windows); follow = moved /"
          " shift (1 = follows the grid). A lock near the random-grid value means no measurable beat relation.")
    save(args, {"checkpoint": args.checkpoint, "subset": args.subset, "windows": n, "guidance": gw,
                "music_guidance": mw, "real_phase": real_angle, "real_lock": real_lock, "random_grid_lock": rand_lock,
                "frozen_lock": frozen_lock, "rows": results})


# ---------------------------------------------------------------------------
def stretch_times(s, L, f, T):
    """Source times (L,) of a window starting near s, played at speed f, kept inside 0..T-1."""
    span = (L - 1) * f
    s = float(min(max(s, 0), max(T - 1 - span, 0)))
    return np.minimum(s + np.arange(L) * f, T - 1)


def resample(x, t, spikes=()):
    """Rows of x (T, D) at fractional times t: linear; `spikes` columns (one-hots) placed at the nearest frame
    of each source spike so none is lost or doubled."""
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    w = (t - lo)[:, None]
    out = ((1 - w) * x[lo] + w * x[hi]).astype(np.float32)
    if len(spikes):
        for c in spikes:
            col = np.full(len(t), x[:, c].min(), np.float32)
            on = np.flatnonzero(x[:, c] > x[:, c].min() + 1e-6)
            on = on[(on >= t[0]) & (on <= t[-1])]
            idx = np.clip(np.round(np.interp(on, t, np.arange(len(t)))).astype(int), 0, len(t) - 1)
            col[idx] = x[on, c]
            out[:, c] = col
    return out


def stretched_cond(val, i, f, mode, cfg):
    """Music input of window i played at speed f: all features, or only the beat columns."""
    from beat2body.data import EDGE_SPIKES, beat_columns
    r = val.rows[i]
    vid, s, L = r["video_id"], int(r["start_frame"]), val.seq_len
    full = val.music[vid]["audio"]
    orig = full[s:s + L].copy()
    if f == 1.0:
        return torch.from_numpy(orig)
    t = stretch_times(s, L, f, len(full))
    spikes = EDGE_SPIKES if cfg["feature_set"] == "edge" else []
    st = resample(full, t, spikes)
    if mode == "beats":
        cols = beat_columns(cfg["feature_set"])
        orig[:, cols] = st[:, cols]
        st = orig
    return torch.from_numpy(st)


def stretched_real(val, i, f):
    """Real motion of window i time-stretched by f (the same resampling as the music)."""
    r = val.rows[i]
    vid, s, L = r["video_id"], int(r["start_frame"]), val.seq_len
    m = val.videos[(val.tool, vid)]["motion"]
    T = min(len(m), val.music[vid]["T"])
    return torch.from_numpy(resample(m[:T], stretch_times(s, L, f, T)))


def period_fit(j, p):
    from beat2body.music_fit import autocorr, envelope
    env = envelope(j)
    return (autocorr(env, p) + autocorr(env, 2 * p)) / 2


def run_tempo_stretch(args):
    gen, bundle, cfg, val, _, _, _ = load(args)
    real_m, _, genre, _ = windows(val)
    n = len(real_m)
    from beat2body.train import guidance_weights
    gw, mw = guidance_weights(args, cfg["guidance"])
    P = np.array([float(np.median(np.diff(val.music[r["video_id"]]["beats"]))) for r in val.rows[:n]])
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, n, n) for _ in range(200)]

    def delta(js, f):                     # per window: S(P / f) - S(P)
        return np.array([period_fit(j, p / f) - period_fit(j, p) for j, p in zip(js, P)])

    real1 = absolute_joints(real_m).numpy()
    base = absolute_joints(generate(gen, torch.stack([stretched_cond(val, i, 1.0, "all", cfg) for i in range(n)]),
                                    genre, args, gw, mw)).numpy()
    base_speed = mean_speed(base)
    print(f"{n} val windows ({args.subset}); beat period median {np.median(P):.1f} frames")
    print(f"{'stretch':>8s}{'factor':>8s}{'response':>10s}{'follow':>9s}{'+/-':>7s}{'moved':>8s}{'speed':>8s}"
          f"   real dance stretched: {'response':>9s}{'moved':>7s}")
    rows = []
    for f in args.factors:
        realf = absolute_joints(torch.stack([stretched_real(val, i, f) for i in range(n)])).numpy()
        r_real_w = delta(realf, f) - delta(real1, f)
        r_real, moved_real = float(r_real_w.mean()), float((r_real_w > 0).mean())
        for mode in args.stretch:
            audio = torch.stack([stretched_cond(val, i, f, mode, cfg) for i in range(n)])
            j = absolute_joints(generate(gen, audio, genre, args, gw, mw)).numpy()
            r_w = delta(j, f) - delta(base, f)
            resp = float(r_w.mean())
            follow = resp / r_real if abs(r_real) > 1e-9 else float("nan")
            se = float(np.std([r_w[b].mean() / r_real_w[b].mean() for b in boot]))
            moved = float((r_w > 0).mean())
            row = {"stretch": mode, "factor": f, "response": resp, "follow": follow, "follow_se": se,
                   "moved": moved, "speed": mean_speed(j) / base_speed, "real_response": r_real,
                   "real_moved": moved_real}
            rows.append(row)
            print(f"{mode:>8s}{f:8.2f}{resp:10.4f}{follow:9.2f}{se:7.2f}{moved:8.2f}{row['speed']:8.3f}"
                  f"   {'':21s}{r_real:9.4f}{moved_real:7.2f}", flush=True)
    print("response: change of the period fit toward the stretched tempo (vs the unstretched music); follow = "
          "response / real dance stretched (1 = follows like real dance, 0 = ignores tempo); moved: share of "
          "windows whose fit moved toward the new tempo (0.5 = chance).")
    save(args, {"checkpoint": args.checkpoint, "subset": args.subset, "windows": n, "guidance": gw,
                "music_guidance": mw, "median_period": float(np.median(P)), "rows": rows})


def run(args):
    {"guidance": run_guidance, "beat-shift": run_beat_shift, "tempo-stretch": run_tempo_stretch}[args.probe](args)
