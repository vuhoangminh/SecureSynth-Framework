"""
Rule (1) for the Reply: exact one-sided p-values and the smallest detectable
difference for the Fig. 7a match rates.

Input TSV columns (one row per configuration x diagnosis):
    config  diagnosis  syn_match  syn_n  real_match  real_n

Fails if the synthetic-to-real rate exceeds the real-to-real rate,
one-sided p < 0.05.

Usage:
    python scripts/biobank/rule1_exact_test.py --counts rule1_counts.tsv
"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats


def smallest_detectable_rate(p0, n1, n0, alpha=0.05, power=0.8):
    """Synthetic rate the one-sided test detects with the given power (Cohen's h)."""
    h = (stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)) * np.sqrt(1 / n1 + 1 / n0)
    return np.sin(min(np.arcsin(np.sqrt(p0)) + h / 2, np.pi / 2)) ** 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.8)
    args = parser.parse_args()

    df = pd.read_csv(args.counts, sep="\t")
    rows = []
    for r in df.itertuples():
        table = [[r.syn_match, r.syn_n - r.syn_match], [r.real_match, r.real_n - r.real_match]]
        p_exact = stats.fisher_exact(table, alternative="greater")[1]

        p1, p0 = r.syn_match / r.syn_n, r.real_match / r.real_n
        pooled = (r.syn_match + r.real_match) / (r.syn_n + r.real_n)
        se = np.sqrt(pooled * (1 - pooled) * (1 / r.syn_n + 1 / r.real_n))
        p_z = stats.norm.sf((p1 - p0) / se)

        p_detect = smallest_detectable_rate(p0, r.syn_n, r.real_n, args.alpha, args.power)
        rows.append(
            {
                "config": r.config,
                "diagnosis": r.diagnosis,
                "syn_rate_pct": 100 * p1,
                "real_rate_pct": 100 * p0,
                "p_fisher_one_sided": p_exact,
                "p_z_one_sided": p_z,
                "rule1_fail": p_exact < args.alpha,
                "smallest_detectable_diff_pct": 100 * (p_detect - p0),
            }
        )

    pd.set_option("display.float_format", "{:.4g}".format)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
