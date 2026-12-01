"""Collect everything a write-up needs into one report folder, and upload what is missing to Hugging Face.

    python scripts/collect_report.py aws     # SageMaker job records + CloudWatch training logs -> runs/_sagemaker/
    python scripts/collect_report.py build   # tables + figures -> reports/2026-12-01_report/
    python scripts/collect_report.py upload  # job records, logs, local-only run files, the report -> HF

Light: no GPU. `aws` needs AWS credentials (us-east-1 and us-west-2, where the jobs ran); `build` and `upload` need
read/write access to SizheZ03/beat2body-runs (`hf auth login` or HF_TOKEN).

What `build` writes (all from the files on Hugging Face, the local metrics.jsonl and the SageMaker records):
  runs.csv           every training run: label, job, region, instance, hours, settings, best step and val loss
  aws_jobs.csv       every SageMaker job (including stopped duplicates and the pose-extraction jobs)
  test_metrics.csv   one row per run: its newest test evaluation (which file and which real reference it used)
  genre_metrics.csv  per-genre results of the five candidate models (long format: model, genre, metric, value, real)
  contact_head.csv   contact-head accuracy (stage C models)
  results.json       the raw evaluation JSONs of the candidate models, keyed by label
  figures/*.png      validation loss curves, test metrics vs real, per-genre sliding and body-size ratios
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_REPO = "SizheZ03/beat2body-runs"
REGIONS = ["us-east-1", "us-west-2"]
JOBS_DIR = os.path.join(ROOT, "runs", "_sagemaker")
OUT = os.path.join(ROOT, "reports", "2026-12-01_report")
CANDIDATES = ["4.1", "4.4b", "6.1", "6.2", "6.3"]
EVAL_PRIORITY = ["feet2_raw_genre", "feet2_raw_head", "feet2_raw", "four_run_full", ""]  # newest protocol first
# Okabe-Ito (colour-blind safe), fixed per model; real is grey
COLORS = {"4.1": "#0072B2", "4.4b": "#E69F00", "6.1": "#009E73", "6.2": "#D55E00", "6.3": "#CC79A7",
          "real": "#7f7f7f"}


# ---------------------------------------------------------------- registry
def registry():
    """[(label, [job name fragments], status)] from the 'All runs' table of docs/MODELS.md."""
    rows, on = [], False
    for line in open(os.path.join(ROOT, "docs", "MODELS.md")):
        if line.startswith("## All runs"):
            on = True
        elif on and line.startswith("## "):
            break
        elif on and line.startswith("| ") and "`" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            label = cells[0].strip("*")
            rows.append((label, re.findall(r"`([^`]+)`", cells[1]), cells[-1].strip("*")))
    return rows


def run_dirs():
    base = os.path.join(ROOT, "runs")
    return sorted(d for d in os.listdir(base) if d.startswith("beat2body-") and os.path.isdir(os.path.join(base, d)))


def match(frags, names):
    for f in frags:
        hit = [n for n in names if f in n]
        if hit:
            return hit[0]
    return None


# ---------------------------------------------------------------- aws
def _jsonable(o):
    if isinstance(o, datetime):
        return o.isoformat()
    raise TypeError(type(o))


def aws(args):
    import boto3
    os.makedirs(JOBS_DIR, exist_ok=True)
    for region in REGIONS:
        s = boto3.Session(region_name=region)
        sm, logs = s.client("sagemaker"), s.client("logs")
        names = []
        for page in sm.get_paginator("list_training_jobs").paginate(NameContains="beat2body"):
            names += [j["TrainingJobName"] for j in page["TrainingJobSummaries"]]
        print(f"[aws] {region}: {len(names)} jobs")
        for n in names:
            jpath, lpath = os.path.join(JOBS_DIR, n + ".json"), os.path.join(JOBS_DIR, n + ".log")
            if os.path.exists(jpath) and os.path.exists(lpath) and not args.refresh:
                continue
            d = sm.describe_training_job(TrainingJobName=n)
            d.pop("ResponseMetadata", None)
            d["Region"] = region
            json.dump(d, open(jpath, "w"), indent=1, default=_jsonable)
            lines = []
            try:
                streams = logs.describe_log_streams(logGroupName="/aws/sagemaker/TrainingJobs",
                                                    logStreamNamePrefix=n + "/")["logStreams"]
            except logs.exceptions.ResourceNotFoundException:
                streams = []
            for st in streams:
                kw = dict(logGroupName="/aws/sagemaker/TrainingJobs", logStreamName=st["logStreamName"],
                          startFromHead=True)
                if len(streams) > 1:
                    lines.append(f"===== {st['logStreamName']}")
                while True:
                    r = logs.get_log_events(**kw)
                    lines += [e["message"].rstrip("\n") for e in r["events"]]
                    if r["nextForwardToken"] == kw.get("nextToken"):
                        break
                    kw["nextToken"] = r["nextForwardToken"]
            open(lpath, "w").write("\n".join(lines) + "\n")
            print(f"  {n}: {d['TrainingJobStatus']}, {len(lines)} log lines")


def aws_jobs():
    out = []
    if not os.path.isdir(JOBS_DIR):
        return out
    for f in sorted(os.listdir(JOBS_DIR)):
        if f.endswith(".json"):
            d = json.load(open(os.path.join(JOBS_DIR, f)))
            rc = d.get("ResourceConfig", {})
            out.append({
                "job": d["TrainingJobName"], "region": d["Region"], "status": d["TrainingJobStatus"],
                "secondary_status": d.get("SecondaryStatus"), "instance": rc.get("InstanceType"),
                "spot": d.get("EnableManagedSpotTraining"), "created": d.get("CreationTime", "")[:19],
                "train_hours": round((d.get("TrainingTimeInSeconds") or 0) / 3600, 2),
                "billable_hours": round((d.get("BillableTimeInSeconds") or 0) / 3600, 2),
                "failure": (d.get("FailureReason") or "")[:120],
                "model_s3": d.get("ModelArtifacts", {}).get("S3ModelArtifacts", "")})
    return out


# ---------------------------------------------------------------- build
def metrics_rows(run):
    p = os.path.join(ROOT, "runs", run, "metrics.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def hf_files():
    from huggingface_hub import HfApi
    return set(HfApi().list_repo_files(HF_REPO))


def hf_json(path):
    from huggingface_hub import hf_hub_download
    return json.load(open(hf_hub_download(HF_REPO, path)))


def newest_eval(run, files):
    for tag in EVAL_PRIORITY:
        p = f"runs/{run}/eval_test{'_' + tag if tag else ''}.json"
        if p in files:
            return tag or "(first protocol)", p
    return None, None


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def num(v, nd=4):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(v, nd)


SETTINGS = ["params", "recipe", "d_model", "layers", "steps", "scale_norm", "bone_weight", "energy_weight",
            "energy_shape", "foot_contact", "foot_weight", "root_accel_weight", "foot_max_t", "gravity_weight",
            "gravity_down_weight", "style_cond", "beat_attn", "select"]
TEST_KEYS = ["FID_k", "FID_p", "Div_k", "Div_p", "BAS", "PFC", "speed", "BeatPow", "BoneCV"]


def build(args):
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    reg, runs, files = registry(), run_dirs(), hf_files()
    jobs = {j["job"]: j for j in aws_jobs()}
    write_csv(os.path.join(OUT, "aws_jobs.csv"), list(jobs.values()))

    label_of, status_of = {}, {}
    for label, frags, status in reg:
        r = match(frags, runs)
        if r:
            label_of[r], status_of[r] = label, status

    run_rows, test_rows, results = [], [], {}
    for run in runs:
        m = metrics_rows(run)
        start = next((r for r in m if r.get("event") == "start"), {})
        done = next((r for r in m if r.get("event") == "done"), {})
        frags = [run.replace("beat2body-diffusion-", "")] + [f for l, fs, _ in reg if label_of.get(run) == l for f in fs]
        job = match([f for f in frags], list(jobs)) or match(re.findall(r"[0-9a-f]{8}", run), list(jobs))
        j = jobs.get(job, {})
        steps_per_s = [r["steps_per_s"] for r in m if "steps_per_s" in r]
        run_rows.append({
            "label": label_of.get(run, ""), "run_folder": run, "sagemaker_job": job or "", "region": j.get("region"),
            "instance": j.get("instance"), "train_hours": j.get("train_hours"), "billable_hours": j.get("billable_hours"),
            **{k: start.get(k) for k in SETTINGS},
            "best_step": done.get("best_step"), "best_val_loss": num(done.get("best_val_loss")),
            "best_val_fid_k": num(done.get("best_val_fid_k")),
            "steps_per_s": num(statistics.median(steps_per_s), 2) if steps_per_s else None,
            "status": status_of.get(run, "")})

        tag, path = newest_eval(run, files)
        if not path:
            continue
        d = hf_json(path)
        gen = d["rows"][0]
        ref = next((r for r in d["rows"] if r["name"].startswith("Real (train")), {})
        feet, phys, drift = d.get("feet", {}), d.get("physics", {}), d.get("long_drift", {})
        test_rows.append({
            "label": label_of.get(run, ""), "run_folder": run, "eval_file": path.split("/")[-1], "protocol": tag,
            "reference": d.get("reference", "all test genres, pre-2026-11-24"), "windows": d.get("windows"),
            **{k: num(gen.get(k)) for k in TEST_KEYS},
            **{f"real_train_{k}": num(ref.get(k)) for k in ["FID_k", "FID_p", "speed", "BeatPow"]},
            **{k: num(feet.get("generated", {}).get(k)) for k in
               ["stance_drift", "swing_speed", "no_foot_planted", "root_jitter", "contact_share"]},
            **{k: num(phys.get("generated", {}).get(k)) for k in
               ["flights", "flight_acc_y_median", "penetration_mean", "acc_down_over_g"]},
            **{f"drift_{k}": num(drift.get("generated", {}).get(k)) for k in ["torso", "thigh", "height"]}})
        if label_of.get(run) in CANDIDATES:
            results[label_of[run]] = {"run_folder": run, "eval_file": path, **d}

    write_csv(os.path.join(OUT, "runs.csv"), run_rows)
    write_csv(os.path.join(OUT, "test_metrics.csv"), test_rows)

    # real test values for the candidates' newest protocol (same for all of them)
    any_c = next(iter(results.values()), None)
    real = {}
    if any_c:
        real = {**{f"{k}": any_c["feet"]["real"].get(k) for k in any_c["feet"]["real"]},
                **{k: any_c["physics"]["real"].get(k) for k in any_c["physics"]["real"]},
                **{f"drift_{k}": v for k, v in any_c["long_drift"]["real"].items()}}
        rt = next(r for r in any_c["rows"] if r["name"].startswith("Real (test)"))
        real.update({k: rt.get(k) for k in TEST_KEYS})
        json.dump(real, open(os.path.join(OUT, "real_test_reference.json"), "w"), indent=1)

    genre_rows, head_rows = [], []
    for label in CANDIDATES:
        d = results.get(label)
        if not d:
            continue
        for g, v in sorted(d.get("by_genre", {}).items()):
            for k, x in v.items():
                if k.startswith("real") or k == "windows":
                    continue
                rk = next((c for c in (f"real_{k}", f"real_train_{k}") if c in v), None)
                genre_rows.append({"model": label, "genre": g, "windows": v.get("windows"), "metric": k,
                                   "value": num(x, 5), "real": num(v.get(rk), 5) if rk else None,
                                   "real_kind": ("train dances, same genre" if rk and "train" in rk else
                                                 "test dances" if rk else "")})
        ch = d.get("contact_head")
        if ch:
            for part in ["all", "heel", "toe"]:
                head_rows.append({"model": label, "on": f"real windows noised to t={ch['real'].get('t')}",
                                  "part": part, **{k: num(x) for k, x in ch["real"][part].items()}})
            head_rows.append({"model": label, "on": "generated motion vs ankle-speed contact", "part": "all",
                              **{k: num(x) for k, x in ch["generated"].items()}})
    write_csv(os.path.join(OUT, "genre_metrics.csv"), genre_rows)
    write_csv(os.path.join(OUT, "contact_head.csv"), head_rows)
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    figures(run_rows, results, real)
    print(f"[build] {len(run_rows)} runs, {len(test_rows)} evaluated, {len(jobs)} SageMaker jobs -> {OUT}")


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)


def figures(run_rows, results, real):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fdir = os.path.join(OUT, "figures")
    by_label = {r["label"]: r["run_folder"] for r in run_rows if r["label"]}

    # 1. validation loss
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in CANDIDATES:
        m = [r for r in metrics_rows(by_label.get(label, "")) if "val_loss" in r and r.get("event") is None]
        if m:
            xs, ys = [r["step"] / 1000 for r in m], [r["val_loss"] for r in m]
            ax.plot(xs, ys, lw=2, color=COLORS[label], label=label)
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=9, color="#333")
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("validation loss")
    ax.set_title("Validation loss, candidate models", loc="left")
    ax.legend(frameon=False, ncol=5, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "val_loss.png"), dpi=150)
    plt.close(fig)

    # 2. test metrics relative to real (1 = real)
    keys = [("FID_k", None), ("FID_p", None), ("speed", "speed"), ("BeatPow", "BeatPow"), ("BoneCV", "BoneCV"),
            ("stance_drift", "stance_drift"), ("swing_speed", "swing_speed"), ("root_jitter", "root_jitter"),
            ("flight_acc_y_median", "flight_acc_y_median"), ("drift_height", "drift_height")]
    models = [l for l in CANDIDATES if l in results]
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    for ax, (k, rk) in zip(axes.flat, keys):
        vals = []
        for l in models:
            d = results[l]
            g = d["rows"][0]
            v = g.get(k)
            if v is None:
                v = d["feet"]["generated"].get(k, d["physics"]["generated"].get(k))
            if v is None and k.startswith("drift_"):
                v = d["long_drift"]["generated"][k[6:]]
            vals.append(v)
        ax.bar(range(len(models)), vals, color=[COLORS[l] for l in models], width=0.7)
        if rk and real.get(rk) is not None:
            ax.axhline(real[rk], color=COLORS["real"], lw=1.5, ls="--")
            ax.annotate("real", (len(models) - 0.5, real[rk]), xytext=(0, 3), textcoords="offset points",
                        ha="right", fontsize=8, color="#555")
        elif k.startswith("FID"):
            ref = next(r for r in results[models[0]]["rows"] if r["name"].startswith("Real (train"))[k]
            ax.axhline(ref, color=COLORS["real"], lw=1.5, ls="--")
            ax.annotate("real train", (len(models) - 0.5, ref), xytext=(0, 3), textcoords="offset points",
                        ha="right", fontsize=8, color="#555")
        ax.set_xticks(range(len(models)), models, fontsize=9)
        ax.set_title(k.replace("_", " "), fontsize=10, loc="left")
        _style(ax)
    fig.suptitle("Test songs (769 windows): candidates vs real dance (dashed)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "test_metrics.png"), dpi=150)
    plt.close(fig)

    # 3. per-genre ratios to real: stance drift and BoneCV (heatmaps, models x genres)
    genres = sorted({g for d in results.values() for g in d.get("by_genre", {})})
    if genres:
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
        for ax, k, title in [(axes[0], "stance_drift", "Planted-foot sliding ÷ real"),
                             (axes[1], "BoneCV", "Body-size variation (BoneCV) ÷ real")]:
            grid = [[results[l]["by_genre"][g][k] / results[l]["by_genre"][g][f"real_{k}"]
                     for g in genres] for l in models]
            im = ax.imshow(grid, cmap="Blues", aspect="auto", vmin=0)
            for i in range(len(models)):
                for j in range(len(genres)):
                    v = grid[i][j]
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 * im.get_clim()[1] else "#222")
            ax.set_xticks(range(len(genres)), [g.replace("_", " ") for g in genres], rotation=35, ha="right",
                          fontsize=8)
            ax.set_yticks(range(len(models)), models, fontsize=9)
            ax.set_title(title + " (1 = like real)", fontsize=10, loc="left")
            fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, "genre_ratios.png"), dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------- upload
def upload(args):
    from huggingface_hub import HfApi, CommitOperationAdd
    api, files = HfApi(), hf_files()
    ops = []
    # SageMaker records and logs
    if os.path.isdir(JOBS_DIR):
        for f in sorted(os.listdir(JOBS_DIR)):
            p = f"sagemaker/{f}"
            ops.append(CommitOperationAdd(p, os.path.join(JOBS_DIR, f)))
    # run files that exist only locally (e.g. 6.3's samples and best/last/raw checkpoints)
    big = []
    for run in run_dirs():
        base = os.path.join(ROOT, "runs", run)
        for dp, _, fs in os.walk(base):
            for f in fs:
                if f.startswith(".") or "__pycache__" in dp:
                    continue
                local = os.path.join(dp, f)
                p = "runs/" + os.path.relpath(local, os.path.join(ROOT, "runs")).replace(os.sep, "/")
                if p not in files:
                    big.append((p, local))
    # the report folder
    for dp, _, fs in os.walk(OUT):
        for f in fs:
            local = os.path.join(dp, f)
            ops.append(CommitOperationAdd("reports/" + os.path.relpath(local, os.path.join(ROOT, "reports")), local))
    print(f"[upload] {len(ops)} records/logs/report files, {len(big)} local-only run files")
    if args.dry_run:
        for p, _ in big:
            print("  run file:", p)
        return
    api.create_commit(HF_REPO, operations=ops, commit_message="Report bundle: SageMaker job records, training logs, "
                      "report tables and figures")
    if big:
        api.create_commit(HF_REPO, operations=[CommitOperationAdd(p, l) for p, l in big],
                          commit_message="Run files that were only local")
    print("[upload] done")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("aws")
    a.add_argument("--refresh", action="store_true", help="fetch again even if already saved")
    sub.add_parser("build")
    u = sub.add_parser("upload")
    u.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    {"aws": aws, "build": build, "upload": upload}[args.cmd](args)


if __name__ == "__main__":
    main()
