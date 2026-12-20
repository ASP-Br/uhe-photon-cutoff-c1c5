#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vectorized Two-Observatory Monte Carlo Validation and Ablation Study
(20 seeds x 2,000 campaigns = 40,000 campaigns per scenario).
Evaluates Type-I false-refutation rate under a worst-case sharp cutoff at E_c = 64 PeV
and statistical power under an unbroken E^-3 spectrum for the full C1-C5 rule vs.
three single-component ablations and the naive rule.
License: MIT
"""

import os
import math
import numpy as np
import pandas as pd
from scipy.stats import poisson, beta as beta_dist, t as t_dist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P_5SIGMA = 2.866515718791933e-7


def min_count_for_5sigma(b_expected: float) -> int:
    """Smallest integer count n >= 1 such that Poisson(X >= n | b_expected) < P_5SIGMA."""
    n = 1
    while poisson.sf(n - 1, b_expected) >= P_5SIGMA:
        n += 1
    return n


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95, one_sided: bool = True) -> float:
    if k >= n:
        return 1.0
    q = conf if one_sided else (1.0 + conf) / 2.0
    return float(beta_dist.ppf(q, k + 1, n - k))


def cohens_h(p_power: float, p_alpha: float) -> float:
    return float(
        2.0 * math.asin(math.sqrt(np.clip(p_power, 0.0, 1.0)))
        - 2.0 * math.asin(math.sqrt(np.clip(p_alpha, 0.0, 1.0)))
    )


def simulate_observatory_batch(rng: np.random.Generator, n_camp: int, ng_mean: float,
                               had_mean: float, sharp_cutoff: bool, ec: float,
                               emin: float, sigma: float, delta: float, gamma: float):
    """Vectorized generation of n_camp campaigns for one observatory, returning counts above ec and emin."""
    # True photons > 10 PeV
    k_ph = rng.poisson(ng_mean, size=n_camp)
    tot_ph = int(k_ph.sum())
    if tot_ph > 0:
        camp_idx = np.repeat(np.arange(n_camp, dtype=np.int32), k_ph)
        e_true = 10.0 * (rng.random(tot_ph) ** (-1.0 / (gamma - 1.0)))
        if sharp_cutoff:
            mask = e_true <= ec
            e_true = e_true[mask]
            camp_idx = camp_idx[mask]
        d_shift = rng.normal(0.0, delta, size=n_camp)
        e_rec = e_true * np.exp(rng.normal(0.0, sigma, size=e_true.size) + d_shift[camp_idx])
        c_ph_ec = np.bincount(camp_idx[e_rec >= ec], minlength=n_camp)
        c_ph_em = np.bincount(camp_idx[e_rec >= emin], minlength=n_camp)
    else:
        c_ph_ec = np.zeros(n_camp, dtype=np.int64)
        c_ph_em = np.zeros(n_camp, dtype=np.int64)

    # Misidentified hadrons > 30 PeV (Pareto index 3.0 -> integral index 2.0)
    k_hd = rng.poisson(had_mean, size=n_camp)
    tot_hd = int(k_hd.sum())
    if tot_hd > 0:
        h_idx = np.repeat(np.arange(n_camp, dtype=np.int32), k_hd)
        e_hd = 30.0 * (rng.random(tot_hd) ** (-0.5))
        c_hd_ec = np.bincount(h_idx[e_hd >= ec], minlength=n_camp)
        c_hd_em = np.bincount(h_idx[e_hd >= emin], minlength=n_camp)
    else:
        c_hd_ec = np.zeros(n_camp, dtype=np.int64)
        c_hd_em = np.zeros(n_camp, dtype=np.int64)

    return c_ph_ec + c_hd_ec, c_ph_em + c_hd_em


def run_scenario(r_misid: float, ng10: int, sharp_cutoff: bool, emin: float,
                 n_seeds: int = 20, n_camp: int = 2000) -> dict:
    sigma, delta, gamma, ec = 0.15, 0.10, 3.0, 64.0
    h_counts = np.array([2.0e5, 1.0e5])
    rel_exp = np.array([1.0, 0.5])

    b_em = h_counts * r_misid * ((30.0 / emin) ** 2)
    b_ec = h_counts * r_misid * ((30.0 / ec) ** 2)
    nmin_em_sum = min_count_for_5sigma(float(b_em.sum()))
    nmin_ec_sum = min_count_for_5sigma(float(b_ec.sum()))
    nmin_em_0 = min_count_for_5sigma(float(b_em[0]))
    nmin_em_1 = min_count_for_5sigma(float(b_em[1]))

    rule_names = [
        "FULL_C1_C5",
        "ABL_A1_no_Eddington_shift",
        "ABL_A2_no_5sigma_bg_test",
        "ABL_A3_no_2nd_observatory",
        "NAIVE_any_Erec_gt_Ec",
    ]
    seed_rates = {k: np.zeros(n_seeds, dtype=np.float64) for k in rule_names}

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(1000 + s_idx)
        n0_ec, n0_em = simulate_observatory_batch(
            rng, n_camp, ng10 * rel_exp[0], h_counts[0] * r_misid, sharp_cutoff, ec, emin, sigma, delta, gamma
        )
        n1_ec, n1_em = simulate_observatory_batch(
            rng, n_camp, ng10 * rel_exp[1], h_counts[1] * r_misid, sharp_cutoff, ec, emin, sigma, delta, gamma
        )

        seed_rates["FULL_C1_C5"][s_idx] = np.mean((n0_em >= 1) & (n1_em >= 1) & ((n0_em + n1_em) >= nmin_em_sum))
        seed_rates["ABL_A1_no_Eddington_shift"][s_idx] = np.mean((n0_ec >= 1) & (n1_ec >= 1) & ((n0_ec + n1_ec) >= nmin_ec_sum))
        seed_rates["ABL_A2_no_5sigma_bg_test"][s_idx] = np.mean((n0_em >= 1) & (n1_em >= 1))
        seed_rates["ABL_A3_no_2nd_observatory"][s_idx] = np.mean((n0_em >= nmin_em_0) | (n1_em >= nmin_em_1))
        seed_rates["NAIVE_any_Erec_gt_Ec"][s_idx] = np.mean((n0_ec >= 1) | (n1_ec >= 1))

    return seed_rates


def main(base_dir: str) -> dict:
    sigma, delta, gamma = 0.15, 0.10, 3.0
    emin = 64.0 * math.exp((gamma - 1.0) * (sigma ** 2) + 3.0 * math.hypot(sigma, delta))
    n_seeds, n_camp = 20, 2000
    total_camp = n_seeds * n_camp
    t_crit = float(t_dist.ppf(0.975, n_seeds - 1))

    rows = []
    for r_misid in (1e-5, 1e-6, 1e-7):
        for ng10 in (100, 1000):
            null_rates = run_scenario(r_misid, ng10, True, emin, n_seeds, n_camp)
            alt_rates = run_scenario(r_misid, ng10, False, emin, n_seeds, n_camp)
            for r_name in null_rates:
                arr_null = null_rates[r_name]
                arr_alt = alt_rates[r_name]
                k_null_tot = int(round(float(arr_null.sum()) * n_camp))
                mean_null = float(arr_null.mean())
                ci_null = float(t_crit * arr_null.std(ddof=1) / math.sqrt(n_seeds))
                mean_alt = float(arr_alt.mean())
                ci_alt = float(t_crit * arr_alt.std(ddof=1) / math.sqrt(n_seeds))
                rows.append({
                    "r_misID": r_misid,
                    "N_gamma_gt_10PeV": ng10,
                    "rule": r_name,
                    "false_refutation_events_40k": k_null_tot,
                    "false_refutation_mean": round(mean_null, 5),
                    "false_refutation_ci95": round(ci_null, 5),
                    "false_refutation_CP95_one_sided_hi": float(f"{clopper_pearson_upper(k_null_tot, total_camp, 0.95, True):.3e}"),
                    "power_mean": round(mean_alt, 4),
                    "power_ci95": round(ci_alt, 4),
                    "cohens_h": round(cohens_h(mean_alt, mean_null), 3)
                })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(base_dir, "data", "simulacao_mc_ablacao_40k.csv"), index=False)

    sub1000 = df[df["N_gamma_gt_10PeV"] == 1000]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    rule_order = [
        ("FULL_C1_C5", "Full C1-C5", "#15803d"),
        ("ABL_A1_no_Eddington_shift", "A1: No Eddington shift", "#b91c1c"),
        ("ABL_A2_no_5sigma_bg_test", "A2: No 5-sigma bg test", "#d97706"),
        ("ABL_A3_no_2nd_observatory", "A3: Single observatory", "#2563eb"),
        ("NAIVE_any_Erec_gt_Ec", "Naive (E_rec > 64 PeV)", "#64748b"),
    ]
    x_pos = np.arange(3)
    width = 0.15
    r_vals = [1e-5, 1e-6, 1e-7]

    for idx, (r_key, r_lbl, col) in enumerate(rule_order):
        sub_r = sub1000[sub1000["rule"] == r_key].set_index("r_misID").reindex(r_vals)
        y_fp = np.maximum(sub_r["false_refutation_mean"].values, 2.0e-5)
        axes[0].bar(x_pos + (idx - 2) * width, y_fp, width=width, color=col, label=r_lbl, alpha=0.9)
        axes[1].bar(x_pos + (idx - 2) * width, sub_r["power_mean"].values, width=width, color=col, label=r_lbl, alpha=0.9)

    axes[0].axhline(7.49e-5, color="#15803d", ls="--", lw=1.2, label="0/40k CP 95% upper bound (7.5e-5)")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["r = 10^-5", "r = 10^-6", "r = 10^-7"])
    axes[0].set_ylabel("Type-I False Refutation Rate (log scale)")
    axes[0].set_title("(a) False Refutation Under Sharp 64 PeV Cutoff (N_g = 1000)")
    axes[0].set_ylim(1e-5, 1.5)
    axes[0].legend(fontsize=7.3, loc="upper right")
    axes[0].grid(True, axis="y", which="both", alpha=0.22)

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["r = 10^-5", "r = 10^-6", "r = 10^-7"])
    axes[1].set_ylabel("Statistical Power (1 - beta)")
    axes[1].set_title("(b) Detection Power Under Unbroken E^-3 Spectrum (N_g = 1000)")
    axes[1].set_ylim(0.0, 1.08)
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].grid(True, axis="y", alpha=0.22)

    fig.tight_layout()
    fig.savefig(os.path.join(base_dir, "figures", "fig2_ablacao_edd_falsa_refutacao.png"), dpi=200)
    fig.savefig(os.path.join(base_dir, "figures", "fig2_ablacao_edd_falsa_refutacao.pdf"))
    plt.close(fig)

    full_sub = df[df["rule"] == "FULL_C1_C5"]
    return {
        "total_campaigns_per_scenario": total_camp,
        "full_rule_max_false_refutations": int(full_sub["false_refutation_events_40k"].max()),
        "full_rule_cp95_upper_one_sided": float(full_sub["false_refutation_CP95_one_sided_hi"].max()),
        "full_rule_power_range_N1000": [
            float(full_sub[full_sub["N_gamma_gt_10PeV"] == 1000]["power_mean"].min()),
            float(full_sub[full_sub["N_gamma_gt_10PeV"] == 1000]["power_mean"].max()),
        ]
    }


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(main(root))
