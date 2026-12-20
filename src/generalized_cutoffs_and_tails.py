#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generalized dimensionless scaling (E_min / E_c), smooth astrophysical cutoff tests
(sharp step, super-exponential alpha=2, exponential alpha=1, unbroken power law),
and non-Gaussian heavy-tail detector resolution robustness via exact Poisson thinning.
License: MIT
"""

import os
import math
import numpy as np
import pandas as pd
from scipy.stats import norm, poisson, beta as beta_dist, t as t_dist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# np.trapz was renamed np.trapezoid in NumPy 2.0; evaluate the fallback lazily
_trapezoid = getattr(np, "trapezoid", None) or np.trapz
P_5SIGMA = 2.866515718791933e-7


def emin_ratio(sigma: float, delta: float, gamma: float, z: float) -> float:
    """Universal dimensionless threshold inflation factor E_min(z) / E_c."""
    return float(math.exp((gamma - 1.0) * (sigma ** 2) + z * math.hypot(sigma, delta)))


def min_count_for_5sigma(b_exp: float) -> int:
    n = 1
    while poisson.sf(n - 1, b_exp) >= P_5SIGMA:
        n += 1
    return n


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    return 1.0 if k >= n else float(beta_dist.ppf(conf, k + 1, n - k))


def build_exceedance_lookup(mode: str, ec: float, e0: float, gamma: float,
                            sigma: float, f_tail: float = 0.0, sigma_tail: float = 0.45):
    """Exact survival probability P(E_true * exp(eps) >= u) over ln(u) via 1D quadrature."""
    if mode == "sharp":
        emax = ec
    elif mode == "superexp":
        emax = 20.0 * ec
    elif mode == "exp":
        emax = 40.0 * ec
    elif mode == "unbroken":
        emax = 1.0e6
    else:
        raise ValueError(f"Unknown spectral mode: {mode}")

    x_grid = np.linspace(math.log(e0), math.log(emax), 4000)
    e_grid = np.exp(x_grid)
    if mode == "sharp":
        pdf_x = np.exp(-(gamma - 1.0) * x_grid)
    elif mode == "superexp":
        pdf_x = np.exp(-(gamma - 1.0) * x_grid - (e_grid / ec) ** 2)
    elif mode == "exp":
        pdf_x = np.exp(-(gamma - 1.0) * x_grid - (e_grid / ec))
    else:
        pdf_x = np.exp(-(gamma - 1.0) * x_grid)

    pdf_x = pdf_x / _trapezoid(pdf_x, x_grid)
    p_true_gt_ec = float(_trapezoid(pdf_x[e_grid > ec], x_grid[e_grid > ec])) if np.any(e_grid > ec) else 0.0

    lnu_grid = np.linspace(math.log(20.0), math.log(1200.0), 600)
    diff = x_grid[None, :] - lnu_grid[:, None]
    sf_mat = (1.0 - f_tail) * norm.cdf(diff / sigma)
    if f_tail > 0.0:
        sf_mat = sf_mat + f_tail * norm.cdf(diff / sigma_tail)
    prob_grid = _trapezoid(sf_mat * pdf_x[None, :], x_grid, axis=1)

    def lookup(ln_u_arr: np.ndarray) -> np.ndarray:
        return np.interp(ln_u_arr, lnu_grid, prob_grid, left=prob_grid[0], right=0.0)

    return lookup, p_true_gt_ec


def run_thinned_campaigns(mode: str, z_val: float, f_tail: float = 0.0, sigma_tail: float = 0.45,
                          r_misid: float = 1e-6, ng10: int = 1000, n_seeds: int = 20, n_camp: int = 2000) -> dict:
    ec, e0, sigma, delta, gamma = 64.0, 10.0, 0.15, 0.10, 3.0
    emin = ec * emin_ratio(sigma, delta, gamma, z_val)
    h_counts = np.array([2.0e5, 1.0e5])
    rel_exp = np.array([1.0, 0.5])
    b_em = h_counts * r_misid * ((30.0 / emin) ** 2)
    nmin_sum = min_count_for_5sigma(float(b_em.sum()))
    lookup, p_true_gt_ec = build_exceedance_lookup(mode, ec, e0, gamma, sigma, f_tail, sigma_tail)

    rates = np.zeros(n_seeds, dtype=np.float64)
    ln_emin = math.log(emin)
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(2000 + s_idx)
        c_em = []
        for i in range(2):
            d_shift = rng.normal(0.0, delta, size=n_camp)
            p_pass = lookup(ln_emin - d_shift)
            c_ph = rng.poisson(ng10 * rel_exp[i] * p_pass)
            c_hd = rng.poisson(b_em[i], size=n_camp)
            c_em.append(c_ph + c_hd)
        rates[s_idx] = np.mean((c_em[0] >= 1) & (c_em[1] >= 1) & ((c_em[0] + c_em[1]) >= nmin_sum))

    tot_camp = n_seeds * n_camp
    tot_k = int(round(float(rates.sum()) * n_camp))
    t_crit = float(t_dist.ppf(0.975, n_seeds - 1))
    ci95 = float(t_crit * rates.std(ddof=1) / math.sqrt(n_seeds))
    return {
        "E_min_PeV": round(emin, 2),
        "ratio_Emin_Ec": round(emin / ec, 3),
        "P_true_gt_Ec": round(p_true_gt_ec, 5),
        "triggers_40k": tot_k,
        "trigger_rate_mean": round(float(rates.mean()), 5),
        "trigger_rate_ci95": round(ci95, 5),
        "cp95_upper_one_sided": float(f"{clopper_pearson_upper(tot_k, tot_camp):.3e}")
    }


def main(base_dir: str) -> dict:
    # 1. Universal dimensionless multiplier table
    dim_rows = []
    for sig in (0.10, 0.13, 0.15, 0.18, 0.20, 0.25, 0.30):
        for dl in (0.00, 0.07, 0.10, 0.14):
            dim_rows.append({
                "sigma_res": sig,
                "delta_scale": dl,
                "Gamma": 3.0,
                "ratio_z3": round(emin_ratio(sig, dl, 3.0, 3.0), 3),
                "ratio_z4": round(emin_ratio(sig, dl, 3.0, 4.0), 3),
                "ratio_z5": round(emin_ratio(sig, dl, 3.0, 5.0), 3),
            })
    pd.DataFrame(dim_rows).to_csv(os.path.join(base_dir, "data", "universal_dimensionless_ratios.csv"), index=False)

    # 2. Smooth cutoff comparison (sharp, super-exponential alpha=2, exponential alpha=1, unbroken)
    smooth_rows = []
    for mode in ("sharp", "superexp", "exp", "unbroken"):
        for z_val in (3.0, 4.0, 5.0):
            res = run_thinned_campaigns(mode=mode, z_val=z_val, f_tail=0.0, r_misid=1e-6, ng10=1000)
            smooth_rows.append({"spectral_model": mode, "z_quantile": z_val, **res})
    df_smooth = pd.DataFrame(smooth_rows)
    df_smooth.to_csv(os.path.join(base_dir, "data", "smooth_cutoff_comparison_40k.csv"), index=False)

    # 3. Non-Gaussian heavy-tail robustness (sharp cutoff + unbroken power check)
    tail_rows = []
    for sig_t in (0.45, 0.60):
        for f_t in (0.0, 0.01, 0.03, 0.05, 0.10):
            for z_val in (3.0, 4.0, 5.0):
                res_fp = run_thinned_campaigns(mode="sharp", z_val=z_val, f_tail=f_t, sigma_tail=sig_t, r_misid=1e-6, ng10=1000)
                res_pw = run_thinned_campaigns(mode="unbroken", z_val=z_val, f_tail=f_t, sigma_tail=sig_t, r_misid=1e-6, ng10=1000)
                tail_rows.append({
                    "sigma_tail": sig_t,
                    "f_tail": f_t,
                    "z_quantile": z_val,
                    "E_min_PeV": res_fp["E_min_PeV"],
                    "FP_events_40k": res_fp["triggers_40k"],
                    "FP_rate_mean": res_fp["trigger_rate_mean"],
                    "FP_cp95_upper": res_fp["cp95_upper_one_sided"],
                    "power_unbroken": res_pw["trigger_rate_mean"]
                })
    df_tail = pd.DataFrame(tail_rows)
    df_tail.to_csv(os.path.join(base_dir, "data", "nongaussian_tail_robustness_40k.csv"), index=False)

    # Figure 3: (a) Universal dimensionless E_min/E_c curves + (b) Smooth cutoff & non-Gaussian tail response
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    sig_grid = np.linspace(0.05, 0.30, 100)
    for dl, ls in [(0.00, ":"), (0.10, "-"), (0.15, "--")]:
        y_z3 = [emin_ratio(s, dl, 3.0, 3.0) for s in sig_grid]
        y_z4 = [emin_ratio(s, dl, 3.0, 4.0) for s in sig_grid]
        axes[0].plot(sig_grid, y_z3, color="#1d4ed8", ls=ls, lw=1.9, label=f"z=3, delta={dl:.2f}")
        axes[0].plot(sig_grid, y_z4, color="#b91c1c", ls=ls, lw=1.7, label=f"z=4, delta={dl:.2f}")
    # Mark nominal benchmark & LHAASO/Auger points
    axes[0].scatter([0.13, 0.15, 0.15], [emin_ratio(0.13, 0.07, 3.0, 3.0), emin_ratio(0.15, 0.10, 3.0, 3.0), emin_ratio(0.15, 0.14, 3.0, 3.0)],
                    color="#15803d", s=38, zorder=5, label="Detector benchmarks (z=3)")
    axes[0].set_xlabel("Log-Energy Resolution sigma_lnE")
    axes[0].set_ylabel("Dimensionless Multiplier E_min / E_c")
    axes[0].set_title("(a) Universal Dimensionless Threshold Scaling (Gamma = 3)")
    axes[0].set_ylim(1.0, 4.2)
    axes[0].legend(fontsize=7.3, ncol=2, loc="upper left")
    axes[0].grid(True, alpha=0.25)

    # Panel (b): Trigger rates for smooth cutoffs + extreme heavy tail (sigma_tail=0.60, f_tail=5%)
    cats = ["Sharp\nStep", "Super-Exp\n(alpha=2)", "Exp\n(alpha=1)", "Sharp +\n5% Tail (4s)", "Unbroken\nPower Law"]
    sub_z3 = [
        float(df_smooth[(df_smooth["spectral_model"] == "sharp") & (df_smooth["z_quantile"] == 3.0)]["trigger_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "superexp") & (df_smooth["z_quantile"] == 3.0)]["trigger_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "exp") & (df_smooth["z_quantile"] == 3.0)]["trigger_rate_mean"].iloc[0]),
        float(df_tail[(df_tail["sigma_tail"] == 0.60) & (df_tail["f_tail"] == 0.05) & (df_tail["z_quantile"] == 3.0)]["FP_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "unbroken") & (df_smooth["z_quantile"] == 3.0)]["trigger_rate_mean"].iloc[0]),
    ]
    sub_z4 = [
        float(df_smooth[(df_smooth["spectral_model"] == "sharp") & (df_smooth["z_quantile"] == 4.0)]["trigger_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "superexp") & (df_smooth["z_quantile"] == 4.0)]["trigger_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "exp") & (df_smooth["z_quantile"] == 4.0)]["trigger_rate_mean"].iloc[0]),
        float(df_tail[(df_tail["sigma_tail"] == 0.60) & (df_tail["f_tail"] == 0.05) & (df_tail["z_quantile"] == 4.0)]["FP_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "unbroken") & (df_smooth["z_quantile"] == 4.0)]["trigger_rate_mean"].iloc[0]),
    ]
    sub_z5 = [
        float(df_smooth[(df_smooth["spectral_model"] == "sharp") & (df_smooth["z_quantile"] == 5.0)]["trigger_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "superexp") & (df_smooth["z_quantile"] == 5.0)]["trigger_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "exp") & (df_smooth["z_quantile"] == 5.0)]["trigger_rate_mean"].iloc[0]),
        float(df_tail[(df_tail["sigma_tail"] == 0.60) & (df_tail["f_tail"] == 0.05) & (df_tail["z_quantile"] == 5.0)]["FP_rate_mean"].iloc[0]),
        float(df_smooth[(df_smooth["spectral_model"] == "unbroken") & (df_smooth["z_quantile"] == 5.0)]["trigger_rate_mean"].iloc[0]),
    ]
    x = np.arange(len(cats))
    w = 0.25
    floor_v = 2.0e-5
    axes[1].bar(x - w, np.maximum(sub_z3, floor_v), width=w, color="#1d4ed8", alpha=0.9, label="z = 3 (E_min/E_c = 1.80)")
    axes[1].bar(x,     np.maximum(sub_z4, floor_v), width=w, color="#d97706", alpha=0.9, label="z = 4 (E_min/E_c = 2.15)")
    axes[1].bar(x + w, np.maximum(sub_z5, floor_v), width=w, color="#15803d", alpha=0.9, label="z = 5 (E_min/E_c = 2.58)")
    axes[1].axhline(7.49e-5, color="#15803d", ls="--", lw=1.1, label="0/40k CP95 bound (7.5e-5)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats, fontsize=8.0)
    axes[1].set_ylabel("Campaign Trigger Rate (log scale)")
    axes[1].set_title("(b) Smooth Cutoffs & Heavy-Tail Stress Test (N_g = 1000)")
    axes[1].set_ylim(1e-5, 1.8)
    axes[1].legend(fontsize=7.3, loc="upper left")
    axes[1].grid(True, axis="y", which="both", alpha=0.22)

    fig.tight_layout()
    fig.savefig(os.path.join(base_dir, "figures", "fig3_universal_dimensionless_and_cutoffs.png"), dpi=200)
    fig.savefig(os.path.join(base_dir, "figures", "fig3_universal_dimensionless_and_cutoffs.pdf"))
    plt.close(fig)

    return {
        "ratio_nominal_z3": round(emin_ratio(0.15, 0.10, 3.0, 3.0), 4),
        "ratio_nominal_z4": round(emin_ratio(0.15, 0.10, 3.0, 4.0), 4),
        "ratio_nominal_z5": round(emin_ratio(0.15, 0.10, 3.0, 5.0), 4),
        "superexp_z3_rate": float(sub_z3[1]),
        "superexp_z4_rate": float(sub_z4[1]),
        "exp_z3_rate": float(sub_z3[2]),
        "exp_z4_rate": float(sub_z4[2]),
        "exp_z5_rate": float(sub_z5[2]),
        "heavy_tail_4sigma_5pct_z3_FP": float(sub_z3[3]),
        "heavy_tail_4sigma_5pct_z4_FP": float(sub_z4[3]),
        "heavy_tail_4sigma_5pct_z5_FP": float(sub_z5[3])
    }


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(main(root))
