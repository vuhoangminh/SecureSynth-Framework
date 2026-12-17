"""
Rerun of the L3 Cancer privacy audit for the Reply (items 1-3).

1. Anonymeter singling-out, linkability, inference against the held-out test
   split, with 95% CI and the number of attacks actually run.
2. Membership inference (DOMIAS, prior mode): the published setup (legacy),
   a balanced train-vs-holdout setup with bootstrap CI, and a
   holdout-vs-holdout null that should give AUC ~0.5.
3. Distance to closest record: share of synthetic records whose nearest real
   record is a training record (equals the training share, 0.8, when there is
   no memorization), plus exact and near copies of records unique on the
   quasi-identifiers.

All three run in raw space: members are the raw rows the model was trained on
(found by matching the run folder's preprocessed_inverse.csv to the raw table),
non-members are the other raw rows, and the synthetic data is
synthetic_full_inverse.csv. The three tables share one simple encoding.
The model-space files (preprocessed.csv, synthetic_full.csv) cannot be compared
with today's D.data_train / D.data_test: not one row matches.

Two opt-in extras:
- --subgroups: items 2-3 split by diagnosis (icd9_code) into rare and common codes.
- --leak FRAC: positive (or null) control. FRAC of the synthetic rows are replaced
  by real training rows (--leak_source train) or holdout rows (--leak_source hold),
  with small noise on the numeric columns, so the right answer is known.

Only aggregate numbers are written out.

Usage:
    python scripts/biobank/main_audit_rerun.py --model tabsyn
    python scripts/biobank/main_audit_rerun.py --model tabsyn_corrdst --subgroups --skip dcr mia anonymeter
    python scripts/biobank/main_audit_rerun.py --model tabsyn_corrdst --leak 0.05 --skip anonymeter
"""

import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import multivariate_normal
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DATASET = "biobank_phase3_cancer_all"
DIAGNOSIS = "icd9_code"

# The synthetic files behind Supplementary Table S2 (lv_0 runs, see scripts/latex/gen_nature_results.py).
# Each entry is a run folder; the audit reads its raw-space files (preprocessed_inverse.csv, synthetic_full_inverse.csv).
ROOT = "database/20250828_paper_phase3"  # relative to the repo root (run from there)
SYNTHETIC = {
    "tabsyn": f"{ROOT}/biobank_phase3_cancer_all-tabsyn-lv_0-bs_500-epochs_10000-dt_1024-lr_1.00e-03-fac_9.00e-01-condvec_1",
    "ctgan": f"{ROOT}/biobank_phase3_cancer_all-ctgan-lv_0-bs_1000-epochs_1000-ed_128-dd_256-gd_256-glr_2.00e-04-condvec_1",
    "tvae": f"{ROOT}/biobank_phase3_cancer_all-tvae-lv_0-bs_1000-epochs_1000-ed_128-cd_128-dd_128-l2_1.00e-05-condvec_1",
    # CorrDst runs (TabSyn uses lv_2, CTGAN/TVAE lv_4)
    "tabsyn_corrdst": f"{ROOT}/biobank_phase3_cancer_all-tabsyn-lv_2-bs_500-epochs_10000-dt_1024-lr_1.00e-03-fac_9.00e-01-moment_2-losscorcorr_1.00e+00-lossdis_0.00e+00-condvec_1",
    "ctgan_corrdst": f"{ROOT}/biobank_phase3_cancer_all-ctgan-lv_4-bs_1000-epochs_1000-ed_128-dd_256-gd_256-glr_2.00e-04-moment_4-losscorcorr_1.00e+00-lossdis_1.00e+00-condvec_1",
    "tvae_corrdst": f"{ROOT}/biobank_phase3_cancer_all-tvae-lv_4-bs_1000-epochs_1000-ed_128-cd_128-dd_128-l2_1.00e-05-moment_4-losscorcorr_1.00e+00-lossdis_1.00e+00-condvec_1",
}
# The released Fig. 7a data is tabsyn_corrdst's synthetic_full_inverse.csv (same md5 as the copy in synthetic_phase3).


def synthetic_inverse_csv(folder):
    path = Path(folder) / "synthetic_full_inverse.csv"
    if path.exists():
        return path
    files = [f for f in Path(folder).glob("fake_*_inverse.csv") if f.stem.split("_")[-2].isdigit()]
    return max(files, key=lambda f: int(f.stem.split("_")[-2]))


def read_tsv(path):
    # Some outputs have 1-2 malformed lines (wrong field count); drop them
    with open(path) as f:
        lines = f.readlines()
    n_tabs = lines[0].count("\t")
    good = [line for line in lines if line.count("\t") == n_tabs]
    print(f"{path}: dropped {len(lines) - len(good)} malformed lines of {len(lines)}")
    return pd.read_csv(io.StringIO("".join(good)), sep="\t", header=0, index_col=0)


def _text(col):
    txt = col.astype(object).where(col.notna(), "").astype(str).str.strip()
    return txt.where(~txt.str.lower().isin(["nan", "none", "nat"]), "")


def _is_numeric(txt):
    num = pd.to_numeric(txt.where(txt != ""), errors="coerce")
    return num.notna().sum() == (txt != "").sum()


def match_keys(df, cols):
    """Row keys for matching raw and inverse-transformed rows: dates as YYYY-MM-DD, numbers to 2 decimals."""
    out = pd.DataFrame(index=df.index)
    for c in cols:
        txt = _text(df[c])
        if "date" in c.lower():
            out[c] = pd.to_datetime(txt.where(txt != ""), errors="coerce").dt.strftime("%Y-%m-%d").fillna("nan")
        elif _is_numeric(txt):
            num = pd.to_numeric(txt.where(txt != ""), errors="coerce")
            out[c] = num.map(lambda v: "nan" if pd.isna(v) else f"{round(v, 2) + 0.0:.2f}")
        else:
            out[c] = txt.str.lower().replace("", "nan")
    return out


def find_members(raw, mem):
    """Positions in raw of the training rows, matched on all columns whose values agree after inverse transform."""
    cols = list(mem.columns)
    k_raw, k_mem = match_keys(raw, cols), match_keys(mem, cols)
    good = [c for c in cols if k_mem[c].isin(set(k_raw[c])).mean() >= 0.999]
    print(f"matching on {len(good)} of {len(cols)} columns; left out: {sorted(set(cols) - set(good))}")
    h_raw = pd.util.hash_pandas_object(k_raw[good], index=False).values
    h_mem = pd.util.hash_pandas_object(k_mem[good], index=False).values
    r = pd.DataFrame({"h": h_raw, "i_raw": np.arange(len(raw))}).drop_duplicates("h", keep=False)
    pairs = pd.DataFrame({"h": h_mem, "i_mem": np.arange(len(mem))}).merge(r, on="h")
    unmatched = np.setdiff1d(np.arange(len(mem)), pairs.i_mem.values)
    print(f"training rows matched to one raw row: {len(pairs)} of {len(mem)}; unmatched: {len(unmatched)}")
    return pairs.i_raw.values, unmatched


def encode(frames, ref):
    """One numeric encoding for raw-space tables: dates as days since 1800, categories as shared codes,
    missing numbers as a 0/1 indicator plus the median of ref. Columns constant in the real or the synthetic
    data, and duplicate columns, are dropped (the density estimate in DOMIAS needs them gone).
    Returns the encoded frames and the names of the numeric (non-category, non-indicator) columns."""
    out = {k: pd.DataFrame(index=v.index) for k, v in frames.items()}
    numeric = []
    for c in ref.columns:
        txts = {k: _text(v[c]) for k, v in frames.items()}
        if "date" in c.lower():
            vals = {k: (pd.to_datetime(t.where(t != ""), errors="coerce") - pd.Timestamp("1800-01-01")).dt.days.astype(float)
                    for k, t in txts.items()}
        elif all(_is_numeric(t) for t in txts.values()):
            vals = {k: pd.to_numeric(t.where(t != ""), errors="coerce") for k, t in txts.items()}
        else:
            cats = sorted(set().union(*[set(t[t != ""]) for t in txts.values()]))
            code = {v: i for i, v in enumerate(cats)}
            for k, t in txts.items():
                out[k][c] = t.map(code).fillna(-1).astype(float)
            continue
        numeric.append(c)
        med = vals["ref"].median() if vals["ref"].notna().any() else 0.0
        has_na = any(v.isna().any() for v in vals.values())
        for k, v in vals.items():
            out[k][c] = v.fillna(med).astype(float)
            if has_na:
                out[k][f"{c}_isna"] = v.isna().astype(float)
    real = pd.concat([out[k] for k in out if k != "fake"])
    keep = [c for c in real.columns if real[c].nunique() > 1 and out["fake"][c].nunique() > 1]
    keep = list(real[keep].T.drop_duplicates().index)
    return {k: v[keep] for k, v in out.items()}, [c for c in numeric if c in keep]


# ---------------------------------------------------------------------------
# 1. Anonymeter
# ---------------------------------------------------------------------------
def _anonymeter_row(name, evaluator, **risk_kwargs):
    risk = evaluator.risk(confidence_level=0.95, **risk_kwargs)
    res = evaluator.results(confidence_level=0.95, **risk_kwargs)
    return {
        "metric": name,
        "risk": risk.value,
        "ci_low": risk.ci[0],
        "ci_high": risk.ci[1],
        "rule2_fail": bool(risk.ci[0] > 0),
        "n_attacks": res.n_attacks,
        "attack_rate": res.attack_rate.value,
        "control_rate": res.control_rate.value,
        "baseline_rate": res.baseline_rate.value,
    }


def run_anonymeter(df_train, df_fake, df_hold, key_fields, sensitive_fields, args):
    from anonymeter.evaluators import (
        SinglingOutEvaluator,
        LinkabilityEvaluator,
        InferenceEvaluator,
    )

    rows = []
    n_attacks = min(args.n_attacks, len(df_hold))
    # Singling-out success depends on dataset size, so training is subsampled
    # to the control size; otherwise a clean release can fail rule (2).
    df_train_eq = df_train.sample(n=len(df_hold), random_state=args.seed)

    for n_cols in [1, 2, 4, 8]:
        mode = "univariate" if n_cols == 1 else "multivariate"
        ev = SinglingOutEvaluator(
            ori=df_train_eq,
            syn=df_fake,
            control=df_hold,
            n_attacks=args.n_attacks_singling_out,
            n_cols=n_cols,
            max_attempts=args.max_attempts,
        )
        ev.evaluate(mode=mode)
        rows.append(_anonymeter_row(f"singling_out_{n_cols}", ev))
        rows[-1]["n_queries_generated"] = len(ev.queries())

    ev = LinkabilityEvaluator(
        ori=df_train,
        syn=df_fake,
        control=df_hold,
        n_attacks=n_attacks,
        aux_cols=(key_fields, sensitive_fields),
        n_neighbors=10,
    )
    ev.evaluate(n_jobs=-2)
    for k in [4, 5, 6, 7, 8, 9, 10]:
        rows.append(_anonymeter_row(f"linkability_{k}", ev, n_neighbors=k))

    for secret in sensitive_fields:
        ev = InferenceEvaluator(
            ori=df_train,
            syn=df_fake,
            control=df_hold,
            aux_cols=key_fields,
            secret=secret,
            n_attacks=n_attacks,
        )
        ev.evaluate(n_jobs=-2)
        rows.append(_anonymeter_row(f"inference_{secret}", ev))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Membership inference (DOMIAS, prior mode)
# ---------------------------------------------------------------------------
def domias_prior_scores(df_fake, df_all_real, X_eval):
    """Same score as compute_domiasmia(mode="prior"): p_synthetic / p_prior."""
    real = df_all_real.to_numpy()
    continuous = np.array(
        [len(np.unique(real[:, i])) >= 10 for i in range(real.shape[1])]
    )
    mean = np.mean(real[:, continuous], axis=0)
    var = np.std(real[:, continuous], axis=0) ** 2

    fake = df_fake.to_numpy()
    try:
        density_gen = stats.gaussian_kde(fake.T)
        p_G = density_gen(X_eval.T)
    except np.linalg.LinAlgError:
        # synthetic rows lie in a lower-dimensional subspace (e.g. a column that is
        # constant in the synthetic data): fit the KDE on its non-degenerate directions
        mu = fake.mean(axis=0)
        _, s, vt = np.linalg.svd(fake - mu, full_matrices=False)
        keep = vt[s > s[0] * 1e-6]
        print(f"KDE singular: using {len(keep)} of {fake.shape[1]} directions")
        density_gen = stats.gaussian_kde(((fake - mu) @ keep.T).T)
        p_G = density_gen(((X_eval - mu) @ keep.T).T)
    p_R = multivariate_normal.pdf(X_eval[:, continuous], mean, np.diag(var))
    return p_G / (p_R + 1e-10)


def auc_with_bootstrap(scores_mem, scores_non, n_boot, rng):
    y = np.r_[np.ones(len(scores_mem)), np.zeros(len(scores_non))]
    s = np.nan_to_num(np.r_[scores_mem, scores_non])
    auc = roc_auc_score(y, s)
    boots = []
    for _ in range(n_boot):
        bm = rng.choice(scores_mem, len(scores_mem))
        bn = rng.choice(scores_non, len(scores_non))
        boots.append(roc_auc_score(y, np.nan_to_num(np.r_[bm, bn])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def run_mia(df_train, df_fake, df_hold, hold_a, hold_b, args, rng):
    from engine.utils.eval_dp_utils import compute_domiasmia

    rows = []
    df_all_real = pd.concat([df_train, df_hold])

    # (a) Published code path (compute_domiasmia, unequal sizes), here on raw-space data.
    legacy = compute_domiasmia(
        df_hold.copy(),
        df_fake,
        df_train,
        df_fake.sample(frac=0.2, random_state=args.seed),
        "prior",
    )
    rows.append({"setup": "legacy_train_vs_holdout", "auc": legacy["dp_domias_mia_auc"]})

    # (b) Published code path on a null: neither set was used for training.
    legacy_null = compute_domiasmia(
        hold_b.copy(),
        df_fake,
        hold_a,
        df_fake.sample(frac=0.2, random_state=args.seed),
        "prior",
    )
    rows.append({"setup": "legacy_null_holdA_vs_holdB", "auc": legacy_null["dp_domias_mia_auc"]})

    # (c) Balanced train-vs-holdout, with bootstrap CI.
    members = df_train.sample(n=len(df_hold), random_state=args.seed)
    for setup, mem, non in [
        ("balanced_train_vs_holdout", members, df_hold),
        ("null_holdA_vs_holdB", hold_a, hold_b),
    ]:
        s_mem = domias_prior_scores(df_fake, df_all_real, mem.to_numpy())
        s_non = domias_prior_scores(df_fake, df_all_real, non.to_numpy())
        auc, lo, hi = auc_with_bootstrap(s_mem, s_non, args.n_boot, rng)
        rows.append(
            {
                "setup": setup,
                "auc": auc,
                "ci_low": lo,
                "ci_high": hi,
                "n_members": len(mem),
                "n_nonmembers": len(non),
                # Diagnostic: scores that are NaN/inf are set to 0 by the metric.
                "frac_nonfinite_members": np.mean(~np.isfinite(s_mem)),
                "frac_nonfinite_nonmembers": np.mean(~np.isfinite(s_non)),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Distance to closest record and copies
# ---------------------------------------------------------------------------
def _scale(scaler, df):
    return np.nan_to_num(scaler.transform(df.to_numpy(dtype=float)))


def share_nearest_is_train(X_query, X_train, X_hold, n_boot, rng):
    """Share of query records whose nearest real record is a training record.

    Without memorization this equals the training share of all real records
    (0.8 for an 80/20 split); copies push it towards 1.
    """
    d_train = NearestNeighbors(n_neighbors=1).fit(X_train).kneighbors(X_query)[0][:, 0]
    d_hold = NearestNeighbors(n_neighbors=1).fit(X_hold).kneighbors(X_query)[0][:, 0]
    nearest_train = (d_train < d_hold) + 0.5 * (d_train == d_hold)
    boots = [rng.choice(nearest_train, len(nearest_train)).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    expected = len(X_train) / (len(X_train) + len(X_hold))
    return nearest_train.mean(), lo, hi, expected


def run_dcr(df_train, df_fake, df_hold, hold_a, hold_b, key_fields, args, rng):
    rows = []
    scaler = StandardScaler().fit(df_train.to_numpy(dtype=float))
    X_train = _scale(scaler, df_train)
    X_fake = _scale(scaler, df_fake)
    X_hold = _scale(scaler, df_hold)

    share, lo, hi, exp = share_nearest_is_train(X_fake, X_train, X_hold, args.n_boot, rng)
    rows.append({"metric": "share_nearest_is_train", "query": "synthetic",
                 "value": share, "ci_low": lo, "ci_high": hi, "expected_if_no_memorization": exp})

    # Null: holdout A plays "synthetic" against training + holdout B.
    X_a, X_b = _scale(scaler, hold_a), _scale(scaler, hold_b)
    share, lo, hi, exp = share_nearest_is_train(X_a, X_train, X_b, args.n_boot, rng)
    rows.append({"metric": "share_nearest_is_train", "query": "null_holdA",
                 "value": share, "ci_low": lo, "ci_high": hi, "expected_if_no_memorization": exp})

    # Near-copy threshold: 1st percentile of holdout-to-training distances,
    # i.e. closer to a training person than 99% of unseen real people are.
    d_hold_train = NearestNeighbors(n_neighbors=1).fit(X_train).kneighbors(X_hold)[0][:, 0]
    thr = np.percentile(d_hold_train, 1)
    d_fake_train_full = NearestNeighbors(n_neighbors=1).fit(X_train).kneighbors(X_fake)
    near = d_fake_train_full[0][:, 0] <= thr
    nn_idx = d_fake_train_full[1][:, 0]

    # Training records unique on the quasi-identifiers.
    qi_counts = df_train.groupby(key_fields, dropna=False).size()
    qi_unique = qi_counts[qi_counts == 1].index
    train_qi = pd.MultiIndex.from_frame(df_train[key_fields])
    train_is_unique = train_qi.isin(qi_unique)

    fake_qi = pd.MultiIndex.from_frame(df_fake[key_fields])
    hold_qi = pd.MultiIndex.from_frame(df_hold[key_fields])
    fake_hits_unique = fake_qi.isin(qi_unique)
    hold_hits_unique = hold_qi.isin(qi_unique)

    exact_rows = df_fake.merge(
        df_train[train_is_unique].drop_duplicates(), how="inner", on=list(df_train.columns)
    )

    rows += [
        {"metric": "n_train_qi_unique", "query": "train", "value": int(train_is_unique.sum())},
        {"metric": "qi_match_to_unique_train_record", "query": "synthetic",
         "value": int(fake_hits_unique.sum()), "rate": fake_hits_unique.mean()},
        {"metric": "qi_match_to_unique_train_record", "query": "holdout_baseline",
         "value": int(hold_hits_unique.sum()), "rate": hold_hits_unique.mean()},
        {"metric": "rule4_exact_copy_of_qi_unique_record", "query": "synthetic",
         "value": len(exact_rows)},
        {"metric": "near_copy_threshold", "query": "p1_holdout_to_train", "value": thr},
        # About 1% by construction of the threshold when nothing is copied.
        {"metric": "near_copy_any", "query": "synthetic",
         "value": int(near.sum()), "rate": near.mean()},
        {"metric": "near_copy_of_qi_unique_record", "query": "synthetic",
         "value": int((near & train_is_unique[nn_idx]).sum())},
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Rare vs common diagnoses (items 2-3 per subgroup)
# ---------------------------------------------------------------------------
def diagnosis_groups(raw_diag, diag, rare_share):
    """'rare' if the code is held by fewer than rare_share of the real people, else 'common'; no code = 'missing'."""
    real = match_keys(raw_diag.to_frame(), [raw_diag.name])[raw_diag.name]
    counts = real[real != "nan"].value_counts()
    common = set(counts[counts >= rare_share * len(real)].index)
    txt = match_keys(diag.to_frame(), [diag.name])[diag.name].to_numpy()
    return np.where(txt == "nan", "missing", np.where(pd.Series(txt).isin(common), "common", "rare"))


def run_subgroups(df_train, df_fake, df_hold, groups, args, rng):
    """Nearest-record share, near copies and balanced DOMIAS within each diagnosis group.
    Groups with fewer than 10 people on any side are not reported (k >= 10)."""
    g_train, g_hold, g_fake = groups["train"], groups["hold"], groups["fake"]
    scaler = StandardScaler().fit(df_train.to_numpy(dtype=float))
    X_train, X_hold, X_fake = (_scale(scaler, d) for d in (df_train, df_hold, df_fake))

    d_train, i_train = NearestNeighbors(n_neighbors=1).fit(X_train).kneighbors(X_fake)
    d_hold = NearestNeighbors(n_neighbors=1).fit(X_hold).kneighbors(X_fake)[0][:, 0]
    d_train = d_train[:, 0]
    nearest_train = (d_train < d_hold) + 0.5 * (d_train == d_hold)
    thr = np.percentile(NearestNeighbors(n_neighbors=1).fit(X_train).kneighbors(X_hold)[0][:, 0], 1)

    df_all_real = pd.concat([df_train, df_hold])
    s_train = domias_prior_scores(df_fake, df_all_real, df_train.to_numpy())
    s_hold = domias_prior_scores(df_fake, df_all_real, df_hold.to_numpy())

    rows = []
    for g in ["rare", "common", "missing"]:
        mt, mh, mf = g_train == g, g_hold == g, g_fake == g
        base = {"group": g, "n_train": int(mt.sum()), "n_hold": int(mh.sum()), "n_synthetic": int(mf.sum())}
        if min(mt.sum(), mh.sum(), mf.sum()) < 10:
            rows.append({**base, "metric": "not_reported_k_below_10"})
            continue
        nt = nearest_train[mf]
        boots = [rng.choice(nt, len(nt)).mean() for _ in range(args.n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({**base, "metric": "share_nearest_is_train", "value": nt.mean(), "ci_low": lo, "ci_high": hi,
                     "expected_if_no_memorization": mt.sum() / (mt.sum() + mh.sum())})
        near = d_train[mf] <= thr
        rows.append({**base, "metric": "near_copy_any", "value": int(near.sum()), "rate": near.mean()})

        sm, sh = s_train[mt], s_hold[mh]
        n = min(len(sm), len(sh))
        sm, sh = rng.choice(sm, n, replace=False), rng.choice(sh, n, replace=False)
        auc, lo, hi = auc_with_bootstrap(sm, sh, args.n_boot, rng)
        rows.append({**base, "metric": "domias_balanced_auc", "value": auc, "ci_low": lo, "ci_high": hi})
        half = len(sh) // 2
        auc, lo, hi = auc_with_bootstrap(sh[:half], sh[half:], args.n_boot, rng)
        rows.append({**base, "metric": "domias_null_holdA_vs_holdB", "value": auc, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Positive / null control: plant real rows in the synthetic data
# ---------------------------------------------------------------------------
def inject_leak(df_fake, g_fake, source, g_source, numeric, frac, noise, rng):
    """Replace frac of the synthetic rows by rows of source, adding Gaussian noise
    (noise x column SD) to the numeric columns so they are near, not exact, copies."""
    n = int(round(frac * len(df_fake)))
    pos = rng.choice(len(df_fake), n, replace=False)
    src = rng.choice(len(source), n, replace=False)
    fake = df_fake.reset_index(drop=True).copy()
    planted = source.iloc[src].reset_index(drop=True).copy()
    for c in numeric:
        planted[c] = planted[c] + rng.normal(0, noise * source[c].std(), n)
    fake.iloc[pos] = planted[fake.columns].to_numpy()
    g = np.array(g_fake, dtype=object)
    g[pos] = np.asarray(g_source)[src]
    print(f"leak: replaced {n} of {len(fake)} synthetic rows by noisy copies of {len(source)} source rows")
    return fake, g


# ---------------------------------------------------------------------------
def load_data(args):
    from engine.datasets import get_dataset

    D = get_dataset(DATASET)
    raw = D.data_original.reset_index(drop=True)
    folder = Path(SYNTHETIC[args.model])
    mem = read_tsv(folder / "preprocessed_inverse.csv")
    path_fake = Path(args.fake) if args.fake else synthetic_inverse_csv(folder)
    print(f"synthetic file: {path_fake}")
    df_fake = read_tsv(path_fake)
    mem, df_fake = mem[raw.columns], df_fake[raw.columns]

    i_mem, unmatched = find_members(raw, mem)
    is_mem = np.zeros(len(raw), dtype=bool)
    is_mem[i_mem] = True
    enc, numeric = encode({"ref": raw[is_mem], "rest": raw[~is_mem], "unmatched": mem.iloc[unmatched], "fake": df_fake}, raw[is_mem])
    g_raw = diagnosis_groups(raw[DIAGNOSIS], raw[DIAGNOSIS], args.rare_share)
    g_fake = diagnosis_groups(raw[DIAGNOSIS], df_fake[DIAGNOSIS], args.rare_share)
    df_train, df_rest, df_fake = enc["ref"], enc["rest"], enc["fake"]

    # Training rows that could not be matched are not non-members: drop their nearest raw row
    if len(unmatched):
        scaler = StandardScaler().fit(df_train.to_numpy())
        nn = NearestNeighbors(n_neighbors=1).fit(_scale(scaler, df_rest))
        drop = np.unique(nn.kneighbors(_scale(scaler, enc["unmatched"]))[1][:, 0])
        df_hold = df_rest.drop(df_rest.index[drop])
    else:
        df_hold = df_rest
    print(f"members {len(df_train)}, non-members {len(df_hold)}, synthetic {len(df_fake)}, encoded columns {df_train.shape[1]}")

    key_fields = [c for c in D.key_fields if c in df_train.columns]
    sensitive_fields = [c for c in D.sensitive_fields if c in df_train.columns]
    print(f"key fields not found in raw space: {[c for c in D.key_fields if c not in df_train.columns]}")
    print(f"sensitive fields not found in raw space: {[c for c in D.sensitive_fields if c not in df_train.columns]}")

    # raw has a 0..n-1 index, kept by the encoded member / holdout frames
    groups = {"train": g_raw[df_train.index], "hold": g_raw[df_hold.index], "fake": g_fake}
    if args.leak > 0:
        rng = np.random.default_rng(args.seed + 1)
        source = df_train if args.leak_source == "train" else df_hold
        df_fake, groups["fake"] = inject_leak(
            df_fake, groups["fake"], source, groups[args.leak_source], numeric, args.leak, args.leak_noise, rng
        )
    for k, g in groups.items():
        print(f"diagnosis groups {k}: {pd.Series(g).value_counts().to_dict()}")
    return df_train, df_hold, df_fake, key_fields, sensitive_fields, groups


def run_audit(df_train, df_hold, df_fake, key_fields, sensitive_fields, args, groups=None):
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(df_hold))
    hold_a = df_hold.iloc[perm[: len(perm) // 2]]
    hold_b = df_hold.iloc[perm[len(perm) // 2 :]]

    out = {}
    for name, fn in [
        ("dcr", lambda: run_dcr(df_train, df_fake, df_hold, hold_a, hold_b, key_fields, args, rng)),
        ("mia", lambda: run_mia(df_train, df_fake, df_hold, hold_a, hold_b, args, rng)),
        ("anonymeter", lambda: run_anonymeter(df_train, df_fake, df_hold, key_fields, sensitive_fields, args)),
        ("subgroups", lambda: run_subgroups(df_train, df_fake, df_hold, groups, args, rng)),
    ]:
        if name in args.skip or (name == "subgroups" and not args.subgroups):
            continue
        start = time.time()
        out[name] = fn()
        print(f"\n== {name} ({time.time() - start:.0f} s)\n{out[name].to_string()}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(SYNTHETIC), required=True)
    parser.add_argument("--fake", default=None, help="override path to synthetic TSV (raw space)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_attacks", type=int, default=10_000)
    parser.add_argument("--n_attacks_singling_out", type=int, default=5_000)
    parser.add_argument("--max_attempts", type=int, default=1_000_000)
    parser.add_argument("--n_boot", type=int, default=1_000)
    parser.add_argument("--skip", nargs="*", default=[], choices=["dcr", "mia", "anonymeter"])
    parser.add_argument("--out", default="database/audit_rerun_raw")
    parser.add_argument("--subgroups", action="store_true", help="also run items 2-3 by rare/common diagnosis")
    parser.add_argument("--rare_share", type=float, default=0.01, help="a code is rare if held by < this share of people")
    parser.add_argument("--leak", type=float, default=0.0, help="share of synthetic rows replaced by real rows")
    parser.add_argument("--leak_source", choices=["train", "hold"], default="train")
    parser.add_argument("--leak_noise", type=float, default=0.05, help="noise SD on numeric columns, in column SDs")
    args = parser.parse_args()

    df_train, df_hold, df_fake, key_fields, sensitive_fields, groups = load_data(args)
    print(f"train {len(df_train)}, holdout {len(df_hold)}, synthetic {len(df_fake)}")
    print(f"key_fields {key_fields}\nsensitive_fields {sensitive_fields}")

    out = run_audit(df_train, df_hold, df_fake, key_fields, sensitive_fields, args, groups)

    tag = args.model + (f"-leak_{args.leak_source}_{args.leak:g}" if args.leak > 0 else "")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        path = out_dir / f"{DATASET}-{tag}-seed{args.seed}-{name}.tsv"
        df.insert(0, "model", tag)
        df.to_csv(path, sep="\t", index=False)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
