"""Does the dance fit *its* music? Measures that a copied training dance cannot pass.

FID, speed, beat-band power and the physics measures compare generated motion with real motion without
looking at which song it was made for, so copying a random training dance of the genre scores like real
dance on all of them. The measures here pair each dance with its own music and with other music:

    python -m beat2body music-fit scorer                                   # once: train the matching scorer
    python -m beat2body music-fit evaluate --checkpoint runs/<job>/model.pt  # val split by default

Rows (same windows, same candidate music for every row):
    model     the model's dance for each window's music and genre
    real      the real dance of the window (ceiling)
    copy      a real training dance of the same genre from ANOTHER song: what copying would score
    frozen    a jittered frozen mean pose (floor)

Measures (each with its chance level):
    tempo_acc     AIST songs have one tempo each; a genre's six songs are 80-130 BPM (house 110-135) in
                  steps of 10 (5). From the motion's speed envelope (detrended), the autocorrelation at
                  one and two beat periods is computed for each of the genre's song tempos; tempo_acc =
                  share of windows whose own song's tempo scores highest (chance 1/6). tempo_margin = own
                  score minus the mean of the other tempos' scores
    lock          beat locking of the motion accents (local minima of the smoothed joint speed) to the
                  window's beat grid: resultant length of their beat phases (as in `probe beat-shift`)
    match_song    a small contrastive scorer (trained on real train pairs, see below) picks the window's
                  own music among music windows of the genre's other songs in the split (chance 1/5
                  on val: 5 songs per genre). NaN on test (one song per genre)
    match_time    the same against windows of the same track at other times (0.5-3 s away; near-copies of
                  the own window, as in looped music, are skipped): timing within the song (chance 1/5)

The scorer: a motion encoder and a music encoder (dilated 1D convolutions, ~2 s receptive field) give one
vector per frame; score = mean over frames of the cosine of the two (so it depends on timing, not only on
style). Trained with InfoNCE on real training windows, every batch from ONE genre (so genre cues do not
help), plus each dance against its own music shifted in time as a hard negative. On val, the songs are
shared with the training split (split by video), so match_song can partly use song-specific choreography;
match_time and tempo_acc cannot.
"""
import json
import os
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn

from beat2body.data import DanceClips, flip_motion, load_meta
from beat2body.evaluate import SUBSETS, windows
from beat2body.model.diffusion import absolute_joints
from beat2body.probe import accent_phase

DOC = __doc__
SCORER = os.path.join("runs", "music_fit_scorer", "scorer.pt")
N_CAND = 4                       # negatives per window for match_song / match_time


def add_args(p):
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("scorer", help="train the music-dance matching scorer on real training windows")
    s.add_argument("--out", default=SCORER)
    s.add_argument("--tool", default="dwpose")
    s.add_argument("--scale-norm", default="dancer", help="body scale of the models to score (6.x: dancer)")
    s.add_argument("--steps", type=int, default=3000)
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--eval-every", type=int, default=500)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="auto")
    e = sub.add_parser("evaluate", help="score a model's dances (and the copy / real / frozen rows)")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--scorer", default=SCORER)
    e.add_argument("--split", default="val", choices=["val", "test"])
    e.add_argument("--subset", choices=list(SUBSETS), default="all")
    e.add_argument("--max-windows", type=int, default=None, help="fewer windows, spread over the split (quick check)")
    e.add_argument("--steps", type=int, default=50, help="DDIM steps")
    e.add_argument("--eta", type=float, default=1.0)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--tag", default="")
    e.add_argument("--device", default="auto")
    e.add_argument("--guidance", type=float, default=None, help="default: the trained value")
    from beat2body.train import add_guidance_args, add_postprocess_args
    add_guidance_args(e)
    add_postprocess_args(e)              # --foot-lock; with stage D code also --soft-lock-t / --soft-lock-strength


def _device(name):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------------------
# tempo
# ---------------------------------------------------------------------------
def song_periods(tool):
    """{(category, music): beat period in frames} over all splits (the published AIST tempo grid)."""
    from beat2body import paths
    out = {}
    for r in load_meta(tool):
        key = (r["category"], r["music"])
        if key not in out:
            b = np.load(paths.feature_path("beats", r["video_id"]))
            out[key] = float(np.median(np.diff(b)))
    return out


def envelope(j):
    """(L, 17, 2) joints -> detrended, lightly smoothed mean joint speed (L-1,)."""
    s = gaussian_filter1d(np.linalg.norm(np.diff(j, axis=0), axis=-1).mean(1), 1.0)
    return s - gaussian_filter1d(s, 10.0)


def autocorr(x, lag):
    """Normalized autocorrelation at a fractional lag (linear between integer lags)."""
    x = x - x.mean()
    var = (x * x).mean()
    if var <= 0:
        return 0.0

    def at(k):
        k = int(k)
        return float((x[:-k] * x[k:]).mean() / var) if 0 < k < len(x) - 1 else 0.0
    lo = int(np.floor(lag))
    w = lag - lo
    return (1 - w) * at(lo) + w * at(lo + 1)


def tempo_fit(j_windows, own_periods, cand_periods):
    """-> (accuracy, mean margin): own song's tempo vs the genre's other tempos, per window."""
    hit, margin = [], []
    for j, own, cands in zip(j_windows, own_periods, cand_periods):
        env = envelope(j)
        sc = np.array([(autocorr(env, p) + autocorr(env, 2 * p)) / 2 for p in cands])
        k = int(np.argmin(np.abs(np.asarray(cands) - own)))
        hit.append(float(sc.argmax() == k))
        margin.append(float(sc[k] - np.delete(sc, k).mean()))
    return float(np.mean(hit)), float(np.mean(margin))


# ---------------------------------------------------------------------------
# matching scorer
# ---------------------------------------------------------------------------
def motion_features(j):
    """(B, L, 17, 2) absolute joints -> (B, L, 70): pelvis-centred joints, their velocity, root velocity."""
    pel = j[:, :, [11, 12]].mean(2)
    rel = (j - pel[:, :, None]).flatten(2)
    vel = torch.diff(rel, dim=1, prepend=rel[:, :1])
    rv = torch.diff(pel, dim=1, prepend=pel[:, :1])
    return torch.nan_to_num(torch.cat([rel, vel, rv], -1))


class Encoder(nn.Module):
    def __init__(self, d_in, width=128, d_out=64, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(d_in, width, 1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.GroupNorm(8, width), nn.GELU(),
                                                  nn.Conv1d(width, width, 5, padding=2 * d, dilation=d))
                                    for d in dilations)
        self.out = nn.Conv1d(width, d_out, 1)

    def forward(self, x):                                   # (B, L, D) -> (B, L, d_out), unit vectors
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        return nn.functional.normalize(self.out(h).transpose(1, 2), dim=-1)


class Scorer(nn.Module):
    def __init__(self, audio_dim, motion_dim=70):
        super().__init__()
        self.motion, self.music = Encoder(motion_dim), Encoder(audio_dim)
        self.log_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        self.register_buffer("m_mean", torch.zeros(motion_dim))
        self.register_buffer("m_std", torch.ones(motion_dim))

    def embed_motion(self, j):
        return self.motion((motion_features(j) - self.m_mean) / self.m_std)

    def embed_music(self, a):
        return self.music(a)

    def score(self, zm, za):
        """Pairwise scores (B, C) between motion (B, L, d) and music (C, L, d) embeddings."""
        return torch.einsum("bld,cld->bc", zm, za) / zm.shape[1] * self.log_scale.exp()

    def paired(self, zm, za):
        """Row-wise scores (B,) between motion i and music i."""
        return (zm * za).sum(-1).mean(-1) * self.log_scale.exp()


def _similar(a, b, thr=0.9):
    """(B, C) bool: music windows that are near copies (looped music, same song in two videos)."""
    fa, fb = a[..., :35].flatten(1), b[..., :35].flatten(1)
    fa, fb = fa - fa.mean(1, keepdim=True), fb - fb.mean(1, keepdim=True)
    return nn.functional.normalize(fa, dim=1) @ nn.functional.normalize(fb, dim=1).T > thr


class PairSampler:
    """Random real (motion, music, time-shifted music) windows of one genre from a split's clips."""

    def __init__(self, ds, seed=0):
        self.ds, self.rng, self.L = ds, np.random.default_rng(seed), ds.seq_len
        self.by_genre = {}
        for i, r in enumerate(ds.rows):
            self.by_genre.setdefault(r["category"], []).append(i)
        self.genres = sorted(self.by_genre)

    def batch(self, n):
        g = self.genres[self.rng.integers(len(self.genres))]
        rows = self.rng.choice(self.by_genre[g], n)
        motion, music, shifted, vids, starts = [], [], [], [], []
        for i in rows:
            r = self.ds.rows[i]
            vid = r["video_id"]
            T = self.ds.music[vid]["T"]
            s, e = int(r["start_frame"]), min(int(r["end_frame"]), T)
            st = s + int(self.rng.integers(0, max(e - s - self.L, 0) + 1))
            d = int(self.rng.integers(15, 91)) * (1 if self.rng.random() < 0.5 else -1)
            sh = st + d if 0 <= st + d <= T - self.L else st - d
            sh = int(np.clip(sh, 0, T - self.L))
            m = self.ds.videos[(self.ds.tool, vid)]["motion"][st:st + self.L]
            if self.rng.random() < 0.5:
                m = flip_motion(m, np.ones((len(m), 17), bool), np.ones(len(m), bool))[0]
            motion.append(m)
            music.append(self.ds.music[vid]["audio"][st:st + self.L])
            shifted.append(self.ds.music[vid]["audio"][sh:sh + self.L])
            vids.append(vid)
            starts.append(st)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(np.stack(x))).float()
        return absolute_joints(t(motion)), t(music), t(shifted), vids, np.array(starts)


def train_scorer(args):
    dev = _device(args.device)
    torch.manual_seed(args.seed)
    kw = dict(seq_len=150, feature_set="edge", augment=False, scale_norm=args.scale_norm)
    train = DanceClips(args.tool, "train", **kw)
    val = DanceClips(args.tool, "val", **kw)
    sampler = PairSampler(train, args.seed)
    audio_dim = train.music[train.rows[0]["video_id"]]["audio"].shape[1]
    model = Scorer(audio_dim).to(dev)
    feats = torch.cat([motion_features(sampler.batch(args.batch_size)[0]) for _ in range(30)]).flatten(0, 1)
    model.m_mean.copy_(feats.mean(0))
    model.m_std.copy_(feats.std(0) + 1e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    cands = MusicCandidates(val, None, seed=args.seed)
    real_m, real_a, _, _ = windows(val)
    real_j = absolute_joints(real_m)
    best, t0 = -1.0, time.time()
    for step in range(1, args.steps + 1):
        j, a, a_shift, vids, starts = sampler.batch(args.batch_size)
        j, a, a_shift = j.to(dev), a.to(dev), a_shift.to(dev)
        zm, za, zs = model.embed_motion(j), model.embed_music(a), model.embed_music(a_shift)
        s = model.score(zm, za)
        same = torch.from_numpy((np.array(vids)[:, None] == np.array(vids)[None]) &
                                (np.abs(starts[:, None] - starts[None]) < 15)).to(dev)
        mask = (_similar(a, a) | same) & ~torch.eye(len(a), dtype=torch.bool, device=dev)
        s = s.masked_fill(mask, float("-inf"))
        ss = model.paired(zm, zs).masked_fill(torch.diagonal(_similar(a, a_shift)), float("-inf"))
        target = torch.arange(len(a), device=dev)
        loss = (nn.functional.cross_entropy(torch.cat([s, ss[:, None]], 1), target)
                + nn.functional.cross_entropy(s.T, target)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"[music-fit] step {step} loss {loss.item():.3f} ({time.time() - t0:.0f} s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            ms, mt = match_rates(model, real_j, real_a, cands, dev)
            model.train()
            print(f"[music-fit] step {step}: real val dances pick their own music: among other songs {ms:.3f}, "
                  f"among other times {mt:.3f} (chance {1 / (N_CAND + 1):.2f})", flush=True)
            if (ms + mt) / 2 > best:
                best = (ms + mt) / 2
                os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                torch.save({"model": model.state_dict(), "audio_dim": audio_dim, "tool": args.tool,
                            "scale_norm": args.scale_norm, "step": step, "stats": train.stats,
                            "val_match_song": ms, "val_match_time": mt}, args.out)
                print(f"[music-fit] saved {args.out}", flush=True)


# ---------------------------------------------------------------------------
# candidates and evaluation
# ---------------------------------------------------------------------------
class MusicCandidates:
    """For each window of a split (in windows() order): N_CAND music windows of the genre's other songs in the
    split, and N_CAND windows of the same track at other times. Fixed by the seed, shared by all rows."""

    def __init__(self, ds, n=None, seed=0, pool=None):
        """pool: rows to draw other songs from (default ds.rows; the whole split when ds is a subset)."""
        rng = np.random.default_rng(seed)
        L, rows = ds.seq_len, ds.rows[:len(ds) if n is None else n]
        by_song = {}
        for r in (ds.rows if pool is None else pool):
            by_song.setdefault((r["category"], r["music"]), []).append(r)
        song, tim = [], []
        for r in rows:
            vid, s = r["video_id"], int(r["start_frame"])
            own = torch.from_numpy(ds.music[vid]["audio"][s:s + L])[None]
            others = [k for k in by_song if k[0] == r["category"] and k[1] != r["music"]]
            if len(others) >= 1:
                picks = rng.choice(len(others), N_CAND, replace=len(others) < N_CAND)
                win = []
                for k in picks:
                    o = by_song[others[k]][int(rng.integers(len(by_song[others[k]])))]
                    os_ = int(o["start_frame"])
                    win.append(ds.music[o["video_id"]]["audio"][os_:os_ + L])
                song.append(torch.from_numpy(np.stack(win)))
            else:
                song.append(None)
            T, win = ds.music[vid]["T"], []
            for _ in range(200):
                if len(win) == N_CAND:
                    break
                d = int(rng.integers(15, 91)) * (1 if rng.random() < 0.5 else -1)
                if 0 <= s + d <= T - L:
                    c = torch.from_numpy(ds.music[vid]["audio"][s + d:s + d + L])[None]
                    if not _similar(c, own).item():
                        win.append(c[0])
            tim.append(torch.stack(win) if len(win) == N_CAND else None)
        self.song, self.time = song, tim


@torch.no_grad()
def match_rates(scorer, j, own_audio, cands, dev, batch=128):
    """-> (match_song, match_time): share of windows whose own music scores above every candidate."""
    rates = {"song": [], "time": []}
    for s in range(0, len(j), batch):
        zm = scorer.embed_motion(j[s:s + batch].float().to(dev))
        own = scorer.paired(zm, scorer.embed_music(own_audio[s:s + batch].float().to(dev))).cpu()
        for kind, lst in (("song", cands.song), ("time", cands.time)):
            for i in range(len(zm)):
                c = lst[s + i]
                if c is None:
                    continue
                sc = scorer.paired(zm[i:i + 1].expand(len(c), -1, -1), scorer.embed_music(c.float().to(dev))).cpu()
                rates[kind].append(float((own[i] > sc).all()))
    return tuple(float(np.mean(rates[k])) if rates[k] else float("nan") for k in ("song", "time"))


def evaluate_model(args):
    from beat2body.data import set_phase_beat_stride
    from beat2body.probe import pick_windows
    set_phase_beat_stride(args.beat_stride)
    from beat2body import train as tr
    from beat2body.train import guidance_weights, load_generator, postprocess
    dev = _device(args.device)
    gen, bundle = load_generator(args.checkpoint, dev)
    if hasattr(tr, "configure_sampling"):
        tr.configure_sampling(gen, args)             # stage D (soft foot lock during sampling), if requested
    cfg = bundle["config"]
    sc_b = torch.load(args.scorer, map_location=dev, weights_only=False)
    scorer = Scorer(sc_b["audio_dim"]).to(dev).eval()
    scorer.load_state_dict(sc_b["model"])
    if sc_b["scale_norm"] != cfg.get("scale_norm", "dataset"):
        print(f"WARNING: scorer trained with scale_norm {sc_b['scale_norm']}, model uses {cfg.get('scale_norm')}")
    for k in ("mean", "std"):
        if not np.allclose(np.asarray(sc_b["stats"][k]), np.asarray(bundle["audio_stats"][k]), atol=1e-4):
            print(f"WARNING: the scorer's and the model's music normalization differ ({k})")
    kw = dict(seq_len=cfg["seq_len"], feature_set=cfg["feature_set"], stats=bundle["audio_stats"], augment=False,
              scale_norm=cfg.get("scale_norm", "dataset"))

    def subset(ds):
        tag = SUBSETS[args.subset]
        if tag:
            ds.rows = [r for r in ds.rows if f"_{tag}_" in r["video_id"]]
        return ds
    ds = subset(DanceClips(cfg["tool"], args.split, **kw))
    all_rows = list(ds.rows)
    if args.max_windows:
        ds = pick_windows(ds, args.max_windows)
    train_ds = subset(DanceClips(cfg["tool"], "train", **kw))
    real_m, audio, genre, beats = windows(ds)
    n = len(real_m)

    # copy: per window, a real training window of the same genre from another song (deterministic)
    rng = np.random.default_rng(args.seed)
    pool = {}
    for i, r in enumerate(train_ds.rows):
        pool.setdefault(r["category"], []).append(i)
    copy_idx = []
    for r in ds.rows[:n]:
        cand = [i for i in pool[r["category"]] if train_ds.rows[i]["music"] != r["music"]]
        copy_idx.append(int(cand[rng.integers(len(cand))]))
    copy_m = windows(train_ds, idx=copy_idx)[0]

    gw, mw = guidance_weights(args, cfg["guidance"])
    torch.manual_seed(args.seed)
    out, t0 = [], time.time()
    for s in range(0, n, args.batch_size):
        print(f"[music-fit] generating {s}/{n} ({time.time() - t0:.0f} s)", flush=True)
        out.append(gen.generate(audio[s:s + args.batch_size], genre[s:s + args.batch_size], guidance=gw,
                                steps=args.steps, eta=args.eta, music_guidance=mw).cpu())
    gen_m = postprocess(torch.cat(out), args)

    real = absolute_joints(real_m)
    frozen = real.mean((0, 1), keepdim=True).expand(n, real.shape[1], -1, -1).clone()
    frozen = frozen + 1e-3 * torch.from_numpy(np.random.default_rng(1).standard_normal(frozen.shape)).float()
    motions = {"model": absolute_joints(gen_m), "real": real, "copy": absolute_joints(copy_m), "frozen": frozen}

    periods = song_periods(cfg["tool"])
    own_p = [periods[(r["category"], r["music"])] for r in ds.rows[:n]]
    cand_p = [sorted(p for (c, _), p in periods.items() if c == r["category"]) for r in ds.rows[:n]]
    cands = MusicCandidates(ds, n, seed=args.seed, pool=all_rows)
    n_tempo = int(np.median([len(c) for c in cand_p]))
    rows = []
    for name, j in motions.items():
        jn = j.numpy()
        acc, margin = tempo_fit(jn, own_p, cand_p)
        ms, mt = match_rates(scorer, j, audio, cands, dev)
        rows.append({"name": name, "tempo_acc": acc, "tempo_margin": margin, "lock": accent_phase(jn, beats)[1],
                     "match_song": ms, "match_time": mt})
    chance = {"tempo_acc": 1 / n_tempo, "match_song": 1 / (N_CAND + 1), "match_time": 1 / (N_CAND + 1)}

    cols = ["tempo_acc", "tempo_margin", "lock", "match_song", "match_time"]
    print(f"\n{args.split} ({args.subset}): {n} windows; checkpoint {args.checkpoint}; scorer {args.scorer} "
          f"(step {sc_b['step']})")
    print(f"{'':10s}" + "".join(f"{c:>14s}" for c in cols))
    for r in rows:
        print(f"{r['name']:10s}" + "".join(f"{r[c]:14.3f}" for c in cols))
    print(f"{'chance':10s}" + "".join(f"{chance[c]:14.3f}" if c in chance else f"{'':14s}" for c in cols))
    print("copy = a real training dance of the same genre from another song. A measure is useful only if real is "
          "well above copy; the model is judged between the two.")
    path = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)),
                        f"music_fit_{args.split}" + (f"_{args.tag}" if args.tag else "") + ".json")
    with open(path, "w") as f:
        json.dump({"checkpoint": args.checkpoint, "scorer": args.scorer, "scorer_step": sc_b["step"],
                   "foot_lock": args.foot_lock, "soft_lock": [getattr(args, "soft_lock_t", 0),
                                                              getattr(args, "soft_lock_strength", None)],
                   "split": args.split, "subset": args.subset, "windows": n, "guidance": gw, "music_guidance": mw, "beat_stride": args.beat_stride, "tempo_guide": [args.tempo_guide, args.tempo_guide_max_t] if getattr(args, "tempo_guide", 0) else None,
                   "steps": args.steps, "eta": args.eta, "seed": args.seed, "chance": chance, "rows": rows}, f,
                  indent=1)
    np.savez_compressed(path.replace(".json", "_motion.npz"), generated=gen_m.numpy(),
                        video_id=np.array([r["video_id"] for r in ds.rows[:n]]),
                        start=np.array([int(r["start_frame"]) for r in ds.rows[:n]]))
    print(f"wrote {path} (+ the generated motion, _motion.npz)")


def run(args):
    {"scorer": train_scorer, "evaluate": evaluate_model}[args.action](args)
