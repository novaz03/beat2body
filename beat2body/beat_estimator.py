"""Beat-distance estimator for the beat-alignment loss (Beat-It, Huang et al. ECCV 2024, Sec. 3.6).

    python -m beat2body beat-estimator --out runs/beat_estimator/estimator.pt [--steps 3000] [--device cuda]

A small transformer reads a motion window's joint velocities and predicts, for every step t -> t+1, the
distance in frames to the nearest kinematic beat (local minimum of the smoothed mean joint speed; the beats
BAS / BAP use), clipped at CLIP frames. Trained on real training windows. Half of the inputs get Gaussian
jitter on the joints while the target stays the clean window's beats, so frame-level shaking does not read as
beats (run 7.2's beat loss was met with jitter). Frozen during diffusion training: the beat loss
(diffusion.beat_estimator_loss) runs it on the predicted clean motion and asks for the beat distances of the
beat condition.

`train --beat-est-weight > 0` pretrains one automatically into the run folder when --beat-estimator is not
given, so a training job needs no extra file.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

CLIP = 15.0                    # frames; longer than half the slowest AIST beat (80 BPM = 22.5 frames)
VEL_SCALE = 10.0               # joint velocities are ~0.01-0.1 torso lengths per frame

DOC = __doc__


class BeatEstimator(nn.Module):
    """(B, L-1, 34) scaled joint velocities -> (B, L-1) distance to the nearest kinematic beat, frames."""

    def __init__(self, d=128, layers=4, heads=4, ff=256, dropout=0.1, inp=34):
        super().__init__()
        from beat2body.model.edge import EncoderLayer, Rotary
        self.config = dict(d=d, layers=layers, heads=heads, ff=ff, dropout=dropout, inp=inp)
        self.rotary = Rotary(d)
        self.inp = nn.Linear(inp, d)
        self.layers = nn.ModuleList([EncoderLayer(d, heads, ff, dropout, self.rotary) for _ in range(layers)])
        self.out = nn.Linear(d, 1)

    def forward(self, v):
        h = self.inp(v)
        for layer in self.layers:
            h = layer(h)
        return nn.functional.softplus(self.out(h)[..., 0]).clamp(max=CLIP)


def velocity_input(j, valid=None):
    """Absolute joints (B, L, 17, 2) -> (B, L-1, 34) scaled velocities (0 where a joint is unobserved)."""
    v = j[:, 1:] - j[:, :-1]
    if valid is not None:
        v = v * (valid[:, 1:] & valid[:, :-1])[..., None].to(v.dtype)
    return v.flatten(-2) * VEL_SCALE


def beat_targets(motion, valid):
    """Per window: distance (frames, clipped) from every step to the nearest kinematic beat, and a usable mask
    (windows with at least 2 kinematic beats). motion (B, L, 38) raw, valid (B, L, 17) bool."""
    from beat2body.data import motion_beats
    B, L = motion.shape[:2]
    out, ok = np.full((B, L - 1), CLIP, np.float32), np.zeros(B, bool)
    t = np.arange(L - 1)
    for i in range(B):
        kb = motion_beats(motion[i].numpy(), valid[i].numpy())
        if len(kb) >= 2:
            out[i] = np.minimum(np.abs(t[:, None] - kb[None]).min(1), CLIP)
            ok[i] = True
    return torch.from_numpy(out), torch.from_numpy(ok)


def load_estimator(path, device="cpu"):
    b = torch.load(path, map_location=device, weights_only=False)
    est = BeatEstimator(**b["config"]).to(device).eval()
    est.load_state_dict(b["model"])
    for p in est.parameters():
        p.requires_grad_(False)
    return est


def _batch(b, dev, jitter_prob=0.0, max_jitter=0.01):
    from beat2body.model.diffusion import absolute_joints
    motion, valid = b["motion"].float(), b["valid"]
    target, ok = beat_targets(motion, valid)
    j = absolute_joints(motion)
    if jitter_prob > 0:
        hit = (torch.rand(len(j)) < jitter_prob).float()[:, None, None, None]
        sigma = torch.rand(len(j))[:, None, None, None] * max_jitter
        j = j + torch.randn_like(j) * sigma * hit
    return velocity_input(j, valid).to(dev), target.to(dev), ok.to(dev)


def evaluate_estimator(est, loader, dev, max_batches=20):
    """MAE (frames) on usable windows, the MAE of predicting the mean distance, and the MAE within 2 frames of
    a beat (where the loss weight is largest)."""
    est.eval()
    err, base, near, n_near, tgt = [], [], [], 0, []
    with torch.no_grad():
        for i, b in enumerate(loader):
            if i >= max_batches:
                break
            v, y, ok = _batch(b, dev)
            if not ok.any():
                continue
            p = est(v)[ok]
            y = y[ok]
            err.append((p - y).abs().flatten())
            tgt.append(y.flatten())
            m = y <= 2
            near.append((p - y).abs()[m])
    err, tgt, near = torch.cat(err), torch.cat(tgt), torch.cat(near)
    return {"mae": float(err.mean()), "mae_mean_baseline": float((tgt - tgt.mean()).abs().mean()),
            "mae_near_beat": float(near.mean())}


def train_estimator(train_ds, val_ds, out, steps=3000, batch_size=64, lr=3e-4, device="cpu", seed=0, log=print):
    torch.manual_seed(seed)
    est = BeatEstimator().to(device)
    opt = torch.optim.AdamW(est.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=g)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    step, t0 = 0, time.time()
    while step < steps:
        for b in loader:
            est.train()
            v, y, ok = _batch(b, device, jitter_prob=0.5)
            if not ok.any():
                continue
            loss = ((est(v) - y) ** 2)[ok].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(est.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 500 == 0 or step == steps:
                log({"event": "beat_estimator", "step": step, "loss": loss.item(),
                     **evaluate_estimator(est, val_loader, device), "seconds": round(time.time() - t0)})
            if step >= steps:
                break
    res = evaluate_estimator(est, val_loader, device, max_batches=10 ** 6)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({"model": est.state_dict(), "config": est.config, "val": res, "steps": steps, "clip": CLIP}, out)
    log({"event": "beat_estimator_done", "out": out, **res})
    return est.eval()


def add_args(p):
    p.add_argument("--out", default=os.path.join("runs", "beat_estimator", "estimator.pt"))
    p.add_argument("--tool", default="dwpose")
    p.add_argument("--scale-norm", default="dancer")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")


def run(args):
    from beat2body.data import DanceClips
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    train = DanceClips(args.tool, "train", scale_norm=args.scale_norm)
    val = DanceClips(args.tool, "val", scale_norm=args.scale_norm)
    train_estimator(train, val, args.out, args.steps, args.batch_size, args.lr, dev, args.seed,
                    log=lambda r: print(json.dumps(r), flush=True))
