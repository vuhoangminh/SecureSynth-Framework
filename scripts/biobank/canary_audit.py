"""
One-run privacy audit of TabSyn with planted records (canaries), Reply item 5.
Steinke, Nasr & Jagielski (2023), "Privacy auditing with one (1) training run".

prepare: copy the cached TabSyn inputs of --src (database/dataset/<src>/*.npy, *.json) to a
         new dataset name --dst, make --m random canaries (each column drawn independently
         from the values seen in training, so every canary is an odd but valid record),
         flip a fair coin for each, and append the "in" canaries to the copy's training
         split only. The original dataset folder and its caches are not touched.
         The canaries and coin flips are saved to database/canary_audit/<dst>/canaries.npz.
train:   run TabSyn on --dst (VAE, diffusion, sampling), see
         scripts/jobs_bianca/canary_audit_biobank_phase3_cancer_all.sh
score:   attack = distance from each canary to its nearest synthetic record (closer = guess
         "in"). For each k, guess "in" for the k closest and "out" for the k farthest canaries,
         count correct guesses, and convert to a 95% lower bound on epsilon (delta = 0):
         under epsilon-DP the number correct is at most Binomial(2k, e^eps / (1 + e^eps)).
         Also reports the AUC of the attack. Only aggregate numbers are written out.

Everything is in TabSyn's model space (the .npy encoding), the same space it trains on.

Usage:
    python scripts/biobank/canary_audit.py prepare --m 1000
    python scripts/biobank/canary_audit.py score --fake <run folder>/fake_10000.csv
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main_audit_rerun import read_tsv  # noqa: E402


def load_split(d, split):
    out = {}
    for item in ["X_num", "X_cat", "y"]:
        f = d / f"{item}_{split}.npy"
        out[item] = np.load(f, allow_pickle=True) if f.exists() else None
    return out


def make_canaries(train, m, rng):
    """Each column drawn independently: numbers uniform within the training range, categories uniform."""
    can = {}
    if train["X_num"] is not None:
        x = train["X_num"].astype(float)
        lo, hi = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
        can["X_num"] = (lo + rng.random((m, x.shape[1])) * (hi - lo)).astype(train["X_num"].dtype)
    for item in ["X_cat", "y"]:
        if train[item] is None:
            continue
        x = train[item] if train[item].ndim == 2 else train[item][:, None]
        cols = [rng.choice(np.unique(x[:, j].astype(str)), m) for j in range(x.shape[1])]
        arr = np.stack(cols, axis=1).astype(x.dtype)
        can[item] = arr if train[item].ndim == 2 else arr[:, 0]
    return can


def prepare(args):
    src, dst = Path(args.root) / "dataset" / args.src, Path(args.root) / "dataset" / args.dst
    secret = Path(args.root) / "canary_audit" / args.dst / "canaries.npz"
    if dst.exists() or secret.exists():
        sys.exit(f"{dst} or {secret} already exists; refusing to overwrite")
    if not (src / "y_train.npy").exists() or not (src / "tabsyn_info.json").exists():
        sys.exit(f"{src} has no cached TabSyn inputs (y_train.npy, tabsyn_info.json)")
    dst.mkdir(parents=True)
    for f in list(src.glob("*.npy")) + list(src.glob("*.json")):
        shutil.copy2(f, dst / f.name)

    rng = np.random.default_rng(args.seed)
    train = load_split(dst, "train")
    can = make_canaries(train, args.m, rng)
    is_in = rng.random(args.m) < 0.5
    for item, arr in can.items():
        np.save(dst / f"{item}_train.npy", np.concatenate([train[item], arr[is_in]]))

    for name in ["info.json", "tabsyn_info.json"]:
        f = dst / name
        if f.exists():
            info = json.loads(f.read_text())
            if "train_num" in info:
                info["train_num"] = int(info["train_num"]) + int(is_in.sum())
            if "train_size" in info:
                info["train_size"] = int(info["train_size"]) + int(is_in.sum())
            f.write_text(json.dumps(info, indent=4))

    secret.parent.mkdir(parents=True, exist_ok=True)
    np.savez(secret, is_in=is_in, **{k: v for k, v in can.items()})
    n_train = len(train["y"]) if train["y"] is not None else len(train["X_num"])
    print(f"{args.m} canaries, {is_in.sum()} in training ({n_train} real training rows); saved {secret}")
    print(f"TabSyn inputs for '{args.dst}' in {dst}")


# ---------------------------------------------------------------------------
def _cat_text(a):
    """Category values as comparable text ('1', '1.0' and 1 all become '1')."""
    s = pd.Series(np.asarray(a).ravel()).astype(str).str.strip()
    num = pd.to_numeric(s, errors="coerce")
    return np.where(num.notna(), num.map(lambda v: f"{v:g}"), s.str.lower()).reshape(np.asarray(a).shape)


def to_matrix(num, cat, sd, levels):
    """Numbers scaled by the training SD; each category one-hot scaled so one mismatch adds 1 to the squared distance."""
    parts = []
    if num is not None:
        parts.append(np.nan_to_num(num.astype(float) / sd))
    for j, lev in enumerate(levels):
        parts.append((cat[:, j][:, None] == lev[None, :]) / np.sqrt(2))
    return np.hstack(parts)


def eps_lower_bound(r, v, alpha=0.05):
    """Largest eps rejected at level alpha: P[Binomial(r, e^eps/(1+e^eps)) >= v] < alpha."""
    if r == 0 or binom.sf(v - 1, r, 0.5) >= alpha:
        return 0.0
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        p = np.exp(mid) / (1 + np.exp(mid))
        lo, hi = (mid, hi) if binom.sf(v - 1, r, p) < alpha else (lo, mid)
    return lo


def score(args):
    d = Path(args.root) / "dataset" / args.dst
    info = json.loads((d / "tabsyn_info.json").read_text())
    names = info["column_names"]
    num_cols = [names[i] for i in info["num_col_idx"]]
    cat_cols = [names[i] for i in info["cat_col_idx"]] + [names[i] for i in info["target_col_idx"]]

    sec = np.load(Path(args.root) / "canary_audit" / args.dst / "canaries.npz", allow_pickle=True)
    is_in = sec["is_in"]
    c_num = sec["X_num"] if "X_num" in sec.files else None
    c_cat = [sec[k] if sec[k].ndim == 2 else sec[k][:, None] for k in ["X_cat", "y"] if k in sec.files]
    c_cat = _cat_text(np.hstack(c_cat)) if c_cat else np.empty((len(is_in), 0))

    fake = read_tsv(args.fake)
    f_num = fake[num_cols].to_numpy(dtype=float) if num_cols else None
    f_cat = _cat_text(fake[cat_cols].to_numpy()) if cat_cols else np.empty((len(fake), 0))

    train = load_split(d, "train")
    sd = np.nanstd(train["X_num"].astype(float), axis=0) if c_num is not None else None
    sd = np.where(sd > 0, sd, 1.0) if sd is not None else None
    levels = [np.unique(np.r_[c_cat[:, j], f_cat[:, j]]) for j in range(c_cat.shape[1])]

    X_fake = to_matrix(f_num, f_cat, sd, levels)
    X_can = to_matrix(c_num, c_cat, sd, levels)
    dist = NearestNeighbors(n_neighbors=1).fit(X_fake).kneighbors(X_can)[0][:, 0]
    s = -dist  # higher = more likely "in"

    rows = [{"metric": "n_canaries", "value": len(is_in)},
            {"metric": "n_in", "value": int(is_in.sum())},
            {"metric": "attack_auc", "value": roc_auc_score(is_in, s)},
            {"metric": "median_dist_in", "value": float(np.median(dist[is_in]))},
            {"metric": "median_dist_out", "value": float(np.median(dist[~is_in]))}]
    order = np.argsort(-s)
    for k in args.k:
        k = min(k, len(s) // 2)
        guess_in, guess_out = order[:k], order[-k:]
        v = int(is_in[guess_in].sum() + (~is_in[guess_out]).sum())
        rows.append({"metric": f"eps_lower_bound_k{k}", "value": eps_lower_bound(2 * k, v),
                     "n_guesses": 2 * k, "n_correct": v})
    out = pd.DataFrame(rows)
    print(out.to_string())
    out_dir = Path(args.root) / "canary_audit" / args.dst
    out.to_csv(out_dir / f"{args.dst}-score.tsv", sep="\t", index=False)
    print(f"saved {out_dir / f'{args.dst}-score.tsv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "score"])
    p.add_argument("--root", default="database")
    p.add_argument("--src", default="biobank_phase3_cancer_all")
    p.add_argument("--dst", default="biobank_phase3_cancer_all_canary")
    p.add_argument("--m", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fake", help="synthetic TSV from the canary run (model space, fake_*.csv)")
    p.add_argument("--k", type=int, nargs="*", default=[10, 25, 50, 100, 250])
    args = p.parse_args()
    prepare(args) if args.step == "prepare" else score(args)


if __name__ == "__main__":
    main()
