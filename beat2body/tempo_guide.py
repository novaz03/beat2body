"""Tempo critic and sampling-time tempo guidance (in the spirit of MMC-Dance's beat-phase critic, Patro & Li,
arXiv 2612.01167, aimed at tempo rather than beat hits).

    python -m beat2body tempo-critic --out runs/tempo_critic/critic.pt            # train on real dance (CPU)
    python -m beat2body evaluate --checkpoint runs/<job>/model.pt --tempo-guide 0.01 --tempo-critic runs/tempo_critic/critic.pt
    (also music-fit evaluate, report, sample)

Why tempo and why contrastive: real dancers follow a song's tempo strongly (music-fit tempo_acc 0.55, chance
0.17) but hit individual beats only weakly (beat lock 0.051, random grid 0.026). Losses that rewarded beat hits
directly (runs 7.2, 8.1) were met with jitter, head flicks and limb-length snaps. Here:

  * offset-invariant: the critic scores how strongly the motion repeats at the beat period (and at half and
    double that period), not where the beats fall, so the dancer keeps choosing its own phase;
  * contrastive: the guidance raises the score at the song's tempo relative to six wrong tempos (0.75-1.33x),
    so broadband shaking, which raises every tempo alike, earns nothing;
  * body only: the signals are the speeds of the root, torso, arms and legs (pelvis-relative limbs), each
    normalized by its own RMS; the face is not used, so guidance cannot move the head;
  * sampling only: the generator stays frozen; each denoising step's clean-motion prediction (t < max_t) is
    nudged along the critic gradient, normalized to RMS 1 per window and scaled by eta.

The critic: F[k, h] = |sum_t r_k(t) exp(-2 pi i h t / P)| / T for region signals r_k and harmonics h in
{0.5, 1, 2} cycles per beat; score = scale * sum softplus(w[k, h]) F[k, h]. Trained on real training windows
to pick the song's tempo among the same six wrong-tempo ratios (cross-entropy). 13 parameters.

The song's tempo is read from the beat-phase columns of the music input (the last two beat columns), so guidance
needs no extra input and works for any music with a beat grid.
"""
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn

DOC = __doc__
REGIONS = (("root", None), ("torso", (5, 6, 11, 12)), ("arms", (7, 8, 9, 10)), ("legs", (13, 14, 15, 16)))
HARMONICS = (0.5, 1.0, 2.0)
WRONG_RATIOS = (0.75, 0.85, 0.92, 1.09, 1.18, 1.33)     # wrong tempos, x the song's tempo (avoids 1/2 and 2)


# ---------------------------------------------------------------------------
# critic
# ---------------------------------------------------------------------------
def _gauss(x, sigma):
    """Gaussian smoothing along time of (B, T, K), reflect padding."""
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1).repeat(x.shape[-1], 1, 1)
    y = nn.functional.pad(x.transpose(1, 2), (r, r), mode="reflect")
    return nn.functional.conv1d(y, k, groups=x.shape[-1]).transpose(1, 2)


def region_signals(j, smooth=2.0, detrend=10.0):
    """(B, T, 17, 2) absolute joints -> (B, T-1, 4) speeds of root / torso / arms / legs (limbs pelvis-relative),
    smoothed, detrended and normalized to RMS 1 per window."""
    pel = j[:, :, [11, 12]].mean(2)
    rel = j - pel[:, :, None]

    def speed(x):
        return ((x[:, 1:] - x[:, :-1]) ** 2).sum(-1).add(1e-8).sqrt()
    sp = speed(rel)
    sig = [speed(pel)] + [sp[..., list(idx)].mean(-1) for _, idx in REGIONS[1:]]
    s = _gauss(torch.stack(sig, -1), smooth)
    s = s - _gauss(s, detrend)
    return s / s.pow(2).mean(1, keepdim=True).add(1e-10).sqrt()


class TempoCritic(nn.Module):
    def __init__(self, harmonics=HARMONICS, n_regions=len(REGIONS)):
        super().__init__()
        self.register_buffer("harmonics", torch.tensor(harmonics, dtype=torch.float32))
        self.w = nn.Parameter(torch.zeros(n_regions, len(harmonics)))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def concentration(self, j, periods):
        """(B, T, 17, 2), periods (B, C) frames -> (B, C, K, H) spectral concentration at h / period."""
        r = region_signals(j)                                       # (B, T', K)
        t = torch.arange(r.shape[1], device=r.device, dtype=r.dtype)
        ang = 2 * math.pi * (self.harmonics.to(r.dtype)[None, None, :, None] / periods[..., None, None]) * t
        c = torch.einsum("bcht,btk->bckh", torch.cos(ang), r)
        s = torch.einsum("bcht,btk->bckh", torch.sin(ang), r)
        return (c * c + s * s + 1e-10).sqrt() / r.shape[1]

    def logits(self, j, periods):
        f = self.concentration(j, periods)
        return self.log_scale.exp() * (nn.functional.softplus(self.w)[None, None] * f).sum((-1, -2))


def candidates(own):
    """own (B,) beat periods (frames) -> (B, 1 + 6): the song's tempo first, then the wrong tempos (a tempo
    r times faster has period own / r)."""
    r = torch.tensor(WRONG_RATIOS, dtype=own.dtype, device=own.device)
    return torch.cat([own[:, None], own[:, None] / r[None]], 1)


def period_from_cond(cond, phase_cols):
    """Beat period (frames) of each window from its beat-phase columns (sin, cos); NaN without a beat grid."""
    ph = cond[..., phase_cols].detach().float().cpu().numpy()          # (B, L, 2)
    out = np.full(len(ph), np.nan, np.float32)
    for b, p in enumerate(ph):
        inside = np.abs(p).sum(-1) > 1e-3
        if inside.sum() < 10:
            continue
        t = np.flatnonzero(inside)
        a = np.unwrap(np.arctan2(p[inside, 0], p[inside, 1]))
        slope = np.polyfit(t, a, 1)[0]
        if slope > 1e-3:
            out[b] = 2 * np.pi / slope
    return torch.from_numpy(out)


def load_critic(path, device="cpu"):
    b = torch.load(path, map_location=device, weights_only=False)
    c = TempoCritic(tuple(b.get("harmonics", HARMONICS))).to(device).eval()
    c.load_state_dict(b["model"])
    for p in c.parameters():
        p.requires_grad_(False)
    return c


# ---------------------------------------------------------------------------
# guidance
# ---------------------------------------------------------------------------
class TempoGuide:
    """x0 hook for EDGEDiffusion.sample: on steps t < max_t, x0 += eta * g / rms(g), g = d/dx0 of
    log softmax(critic logits)[song tempo]. prepare(cond) must be called with each batch's music input."""

    def __init__(self, critic, normalizer, eta, max_t=600, phase_cols=(35, 36)):
        self.critic, self.normalizer, self.eta, self.max_t = critic, normalizer, eta, max_t
        self.phase_cols = list(phase_cols)
        self.cands = None
        self.log = []                                     # (time, mean own-tempo probability) per guided step

    def prepare(self, cond):
        own = period_from_cond(cond, self.phase_cols).to(cond.device)
        self.ok = torch.isfinite(own)
        self.cands = candidates(torch.where(self.ok, own, torch.full_like(own, 15.0)))

    def __call__(self, x0, time, probs=None):
        if time >= self.max_t or self.cands is None or not bool(self.ok.any()):
            return x0
        from beat2body.model.diffusion import absolute_joints
        with torch.enable_grad():
            x = x0.detach().float().requires_grad_(True)
            j = absolute_joints(self.normalizer.denorm(x))
            logp = torch.log_softmax(self.critic.logits(j, self.cands.to(x.device)), -1)[:, 0]
            g, = torch.autograd.grad((logp * self.ok.to(x.dtype)).sum(), x)
        self.log.append((int(time), float(logp.detach().exp()[self.ok].mean())))
        rms = g.pow(2).mean((1, 2), keepdim=True).sqrt().clamp(min=1e-12)
        return x0 + (self.eta * g / rms * self.ok.view(-1, 1, 1).to(g.dtype)).to(x0.dtype)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def add_args(p):
    p.add_argument("--out", default=os.path.join("runs", "tempo_critic", "critic.pt"))
    p.add_argument("--tool", default="dwpose")
    p.add_argument("--scale-norm", default="dancer")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-val", type=int, default=2000, help="val windows for the accuracy check")


def _periods(ds):
    from beat2body.music_fit import song_periods
    per = song_periods(ds.tool)
    return np.array([per[(r["category"], r["music"])] for r in ds.rows], np.float32)


def _genre_cands(ds):
    from beat2body.music_fit import song_periods
    per = song_periods(ds.tool)
    return [sorted(p for (c, _), p in per.items() if c == r["category"]) for r in ds.rows]


def accuracy(critic, j, own, genre_cands=None, batch=256):
    """Share of windows whose own tempo scores highest: among the six wrong-tempo ratios (as in training and
    guidance), and among the genre's real song tempos (as music-fit's tempo_acc)."""
    hit_r, hit_g = [], []
    with torch.no_grad():
        for s in range(0, len(j), batch):
            jj, oo = j[s:s + batch], own[s:s + batch]
            hit_r.append((critic.logits(jj, candidates(oo)).argmax(-1) == 0).float())
            if genre_cands is not None:
                for k in range(len(jj)):
                    gc = torch.tensor(genre_cands[s + k], dtype=torch.float32)
                    sc = critic.logits(jj[k:k + 1], gc[None])[0]
                    hit_g.append(float(sc.argmax() == int(torch.argmin((gc - oo[k]).abs()))))
    return float(torch.cat(hit_r).mean()), (float(np.mean(hit_g)) if hit_g else float("nan"))


def run(args):
    from beat2body.data import DanceClips
    from beat2body.evaluate import windows
    from beat2body.model.diffusion import absolute_joints
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    kw = dict(augment=False, scale_norm=args.scale_norm)
    train, val = DanceClips(args.tool, "train", **kw), DanceClips(args.tool, "val", **kw)
    if len(val.rows) > args.max_val:
        keep = np.linspace(0, len(val.rows) - 1, args.max_val).round().astype(int)
        val.rows = [val.rows[i] for i in keep]
    t0 = time.time()
    tj = absolute_joints(windows(train)[0]).float()
    vj = absolute_joints(windows(val)[0]).float()
    tp, vp = torch.from_numpy(_periods(train)), torch.from_numpy(_periods(val))
    v_gc = _genre_cands(val)
    print(f"[tempo-critic] {len(tj)} train / {len(vj)} val windows ({time.time() - t0:.0f} s)", flush=True)

    # references on val: a real dance scored against ANOTHER song's tempo (same genre) is what no relation gives
    other = vp.clone()
    for i, gc in enumerate(v_gc):
        alt = [p for p in gc if abs(p - float(vp[i])) > 0.5]
        other[i] = float(alt[rng.integers(len(alt))])
    critic = TempoCritic()
    opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        idx = torch.from_numpy(rng.integers(0, len(tj), args.batch_size))
        own = tp[idx] * torch.from_numpy(rng.uniform(0.97, 1.03, args.batch_size)).float()   # tempo jitter
        loss = nn.functional.cross_entropy(critic.logits(tj[idx], candidates(own)),
                                           torch.zeros(len(idx), dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == args.steps:
            acc_r, _ = accuracy(critic, vj, vp)
            print(json.dumps({"event": "tempo_critic", "step": step, "loss": round(loss.item(), 4),
                              "val_acc_ratios": round(acc_r, 3), "chance": round(1 / (1 + len(WRONG_RATIOS)), 3),
                              "seconds": round(time.time() - t0)}), flush=True)
    acc_r, acc_g = accuracy(critic, vj, vp, v_gc)
    acc_r_other, acc_g_other = accuracy(critic, vj, other, v_gc)
    w = nn.functional.softplus(critic.w).detach().numpy()
    res = {"val_acc_ratios": acc_r, "val_acc_genre_tempos": acc_g,
           "val_acc_ratios_other_song": acc_r_other, "val_acc_genre_tempos_other_song": acc_g_other,
           "chance_ratios": 1 / (1 + len(WRONG_RATIOS)), "chance_genre": float(np.mean([1 / len(g) for g in v_gc])),
           "weights": {name: dict(zip(map(str, HARMONICS), w[k].round(3).tolist())) for k, (name, _) in
                       enumerate(REGIONS)}, "scale": critic.log_scale.exp().item()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"model": critic.state_dict(), "harmonics": HARMONICS, "wrong_ratios": WRONG_RATIOS,
                "scale_norm": args.scale_norm, "steps": args.steps, "val": res}, args.out)
    print(f"\nTempo critic, val ({len(vj)} real windows):")
    print(f"  own tempo picked among the six wrong-tempo ratios: {acc_r:.3f} (chance {res['chance_ratios']:.3f}); "
          f"scored against another song's tempo: {acc_r_other:.3f}")
    print(f"  own tempo picked among the genre's song tempos:     {acc_g:.3f} (chance {res['chance_genre']:.3f}); "
          f"another song's tempo: {acc_g_other:.3f}")
    print(f"  weights (softplus) per region x harmonic {HARMONICS}:")
    for k, (name, _) in enumerate(REGIONS):
        print(f"    {name:6s} " + " ".join(f"{x:6.3f}" for x in w[k]))
    print(f"wrote {args.out}")
