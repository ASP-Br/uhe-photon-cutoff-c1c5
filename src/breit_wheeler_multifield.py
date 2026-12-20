#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-component Breit-Wheeler gamma-gamma -> e+e- attenuation horizon (0.3 PeV to 50 EeV).
Computes photon mean free path lambda_gg(E) and survival probabilities across:
  1. CMB only (T = 2.7255 K, CODATA 2022)
  2. Galactic local radiation field (CMB + 3-component ISRF + minimal CRB)
  3. Extragalactic conservative minimal Cosmic Radio Background (CMB + CRB_min)
  4. Extragalactic upper radio background (CMB + ARCADE 2; Fixsen et al. 2011)
License: MIT
"""

import os
import math
import numpy as np

# np.trapz was renamed np.trapezoid in NumPy 2.0; evaluate the fallback lazily
_trapezoid = getattr(np, "trapezoid", None) or np.trapz
import pandas as pd
from scipy import constants as C
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ME_EV = C.m_e * (C.c ** 2) / C.e
HBARC_EVM = C.hbar * C.c / C.e
SIGMA_THOMSON = C.physical_constants["Thomson cross section"][0]
KPC_M = 3.085677581491367e19


def sigma_breit_wheeler(s_ev2: np.ndarray) -> np.ndarray:
    thresh = 4.0 * (ME_EV ** 2)
    ratio = np.where(s_ev2 > thresh, thresh / np.maximum(s_ev2, thresh), 1.0)
    beta2 = np.clip(1.0 - ratio, 0.0, 1.0)
    beta = np.sqrt(beta2)
    term_log = (3.0 - beta2 ** 2) * np.log((1.0 + beta) / np.maximum(1.0 - beta, 1e-300))
    term_lin = 2.0 * beta * (2.0 - beta2)
    val = (3.0 * SIGMA_THOMSON / 16.0) * (1.0 - beta2) * (term_log - term_lin)
    return np.where(s_ev2 > thresh, val, 0.0)


def blackbody_density(eps_ev: np.ndarray, temp_k: float) -> np.ndarray:
    kt_ev = C.k * temp_k / C.e
    x = eps_ev / kt_ev
    denom = np.where(x > 500.0, np.inf, np.expm1(np.minimum(x, 500.0)))
    return np.where(x > 500.0, 0.0, (eps_ev ** 2 / (np.pi ** 2 * (HBARC_EVM ** 3))) / denom)


def graybody_normalized(eps_ev: np.ndarray, temp_k: float, target_u_ev_cm3: float) -> np.ndarray:
    raw = blackbody_density(eps_ev, temp_k)
    u_raw = _trapezoid(raw * eps_ev, eps_ev) / 1e6
    return raw * (target_u_ev_cm3 / u_raw)


def cosmic_radio_density(eps_ev: np.ndarray, model: str = "crb_min") -> np.ndarray:
    nu_hz = eps_ev * C.e / C.h
    nu_ghz = nu_hz / 1e9
    if model == "crb_min":
        tb_k = 0.15 * (nu_ghz ** (-2.6))
        cutoff = np.exp(-((2.0e6 / np.maximum(nu_hz, 1.0)) ** 2)) * np.exp(-((nu_ghz / 10.0) ** 2))
    elif model == "arcade2":
        tb_k = 24.1 * ((nu_ghz / 0.310) ** (-2.599))
        cutoff = np.exp(-((2.0e6 / np.maximum(nu_hz, 1.0)) ** 2)) * np.exp(-((nu_ghz / 15.0) ** 2))
    else:
        raise ValueError(f"Unknown radio model: {model}")
    kt_b_ev = C.k * tb_k / C.e
    return (1.0 / (np.pi ** 2 * (HBARC_EVM ** 3))) * eps_ev * kt_b_ev * cutoff


def mean_free_path_kpc(e_pev: float, eps_ev: np.ndarray, mu_grid: np.ndarray, n_field: np.ndarray) -> float:
    e_ev = e_pev * 1.0e15
    s_mat = 2.0 * e_ev * eps_ev[:, None] * (1.0 - mu_grid[None, :])
    ang_kernel = _trapezoid(0.5 * (1.0 - mu_grid) * sigma_breit_wheeler(s_mat), mu_grid, axis=1)
    inv_lambda_m = _trapezoid(n_field * ang_kernel, eps_ev)
    return float((1.0 / inv_lambda_m) / KPC_M)


def main(base_dir: str) -> dict:
    eps = np.logspace(-10, 1.2, 2000)
    mu = np.linspace(-1.0, 1.0, 301)

    n_cmb = blackbody_density(eps, 2.7255)
    n_isrf = (
        graybody_normalized(eps, 30.0, 0.25)
        + graybody_normalized(eps, 250.0, 0.05)
        + graybody_normalized(eps, 4000.0, 0.40)
    )
    n_crb_min = cosmic_radio_density(eps, "crb_min")
    n_crb_arc = cosmic_radio_density(eps, "arcade2")

    n_cmb_cm3 = float(_trapezoid(n_cmb, eps) / 1e6)
    e_th_mean_pev = float((ME_EV ** 2) / (_trapezoid(n_cmb * eps, eps) / _trapezoid(n_cmb, eps)) / 1e15)

    energies_pev = [0.5, 1.0, 2.2, 3.7, 10.0, 30.0, 64.0, 100.0, 115.0, 200.0, 1000.0, 5000.0, 10000.0, 50000.0]
    rows = []
    for ep in energies_pev:
        l_cmb = mean_free_path_kpc(ep, eps, mu, n_cmb)
        l_gal = mean_free_path_kpc(ep, eps, mu, n_cmb + n_isrf + n_crb_min)
        l_min = mean_free_path_kpc(ep, eps, mu, n_cmb + n_crb_min)
        l_arc = mean_free_path_kpc(ep, eps, mu, n_cmb + n_crb_arc)
        rows.append({
            "E_PeV": ep,
            "lambda_CMB_kpc": round(l_cmb, 2),
            "lambda_Galactic_ISRF_kpc": round(l_gal, 2),
            "lambda_Extragal_CRBmin_kpc": round(l_min, 2),
            "lambda_Extragal_ARCADE2_kpc": round(l_arc, 2),
            "surv_GC_8p2kpc_Gal": round(math.exp(-8.2 / l_gal), 4),
            "surv_LMC_50kpc_CRBmin": round(math.exp(-50.0 / l_min), 4),
            "surv_LMC_50kpc_ARCADE2": round(math.exp(-50.0 / l_arc), 4),
            "surv_M31_780kpc_ARCADE2": float(f"{math.exp(-780.0 / l_arc):.3e}")
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(base_dir, "data", "horizonte_gamma_gamma_multicampo.csv"), index=False)

    e_dense = np.logspace(np.log10(0.3), np.log10(50000.0), 40)
    lc_d = [mean_free_path_kpc(e, eps, mu, n_cmb) for e in e_dense]
    lg_d = [mean_free_path_kpc(e, eps, mu, n_cmb + n_isrf + n_crb_min) for e in e_dense]
    lm_d = [mean_free_path_kpc(e, eps, mu, n_cmb + n_crb_min) for e in e_dense]
    la_d = [mean_free_path_kpc(e, eps, mu, n_cmb + n_crb_arc) for e in e_dense]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    axes[0].loglog(e_dense, lc_d, "k--", lw=1.6, label="CMB only (T = 2.7255 K)")
    axes[0].loglog(e_dense, lg_d, "#15803d", lw=2.0, label="Galactic (CMB + ISRF + CRB min)")
    axes[0].loglog(e_dense, lm_d, "#1d4ed8", lw=2.0, label="Extragal. (CMB + CRB min)")
    axes[0].loglog(e_dense, la_d, "#b91c1c", lw=2.1, label="Extragal. (CMB + ARCADE 2)")
    axes[0].axvline(64.0, color="#475569", ls=":", lw=1.2, label="Benchmark cutoff (64 PeV)")
    axes[0].axvline(115.0, color="#6d28d9", ls="-.", lw=1.2, label="Nominal C1 threshold (115 PeV)")
    for dist_kpc, lbl in [(8.2, "Galactic Center (8.2 kpc)"), (50.0, "LMC (50 kpc)"), (780.0, "M31 (780 kpc)")]:
        axes[0].axhline(dist_kpc, color="gray", ls=":", alpha=0.45)
        axes[0].text(0.34, dist_kpc * 1.12, lbl, fontsize=7.5, color="#334155")
    axes[0].set_xlabel("Photon Energy E (PeV)")
    axes[0].set_ylabel("Mean Free Path lambda_gg (kpc)")
    axes[0].set_title("(a) Multi-Field Breit-Wheeler Horizon")
    axes[0].set_ylim(4, 15000)
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].grid(True, which="both", alpha=0.22)

    axes[1].semilogx(e_dense, [math.exp(-8.2 / l) for l in lg_d], "#15803d", lw=2.1, label="GC 8.2 kpc (CMB + ISRF)")
    axes[1].semilogx(e_dense, [math.exp(-50.0 / l) for l in la_d], "#1d4ed8", lw=2.1, label="LMC 50 kpc (CMB + ARCADE 2)")
    axes[1].semilogx(e_dense, [math.exp(-780.0 / l) for l in lc_d], "k--", lw=1.5, label="M31 780 kpc (CMB only)")
    axes[1].semilogx(e_dense, [math.exp(-780.0 / l) for l in la_d], "#b91c1c", lw=2.1, label="M31 780 kpc (CMB + ARCADE 2)")
    axes[1].axvline(64.0, color="#475569", ls=":", lw=1.2)
    axes[1].axvline(115.0, color="#6d28d9", ls="-.", lw=1.2)
    axes[1].set_xlabel("Photon Energy E (PeV)")
    axes[1].set_ylabel("Survival Probability exp(-d / lambda_gg)")
    axes[1].set_title("(b) Attenuation Factor Across Astrophysical Baselines")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(fontsize=7.8, loc="upper left")
    axes[1].grid(True, which="both", alpha=0.22)

    fig.tight_layout()
    fig.savefig(os.path.join(base_dir, "figures", "fig1_horizonte_gg_multicampo.png"), dpi=200)
    fig.savefig(os.path.join(base_dir, "figures", "fig1_horizonte_gg_multicampo.pdf"))
    plt.close(fig)

    r64 = df[df["E_PeV"] == 64.0].iloc[0]
    r115 = df[df["E_PeV"] == 115.0].iloc[0]
    return {
        "n_CMB_cm3": round(n_cmb_cm3, 3),
        "E_threshold_mean_CMB_PeV": round(e_th_mean_pev, 4),
        "lambda_min_2p2PeV_CMB_kpc": float(df[df["E_PeV"] == 2.2]["lambda_CMB_kpc"].iloc[0]),
        "lambda_64PeV_CMB_kpc": float(r64["lambda_CMB_kpc"]),
        "lambda_64PeV_Galactic_kpc": float(r64["lambda_Galactic_ISRF_kpc"]),
        "lambda_115PeV_CMB_kpc": float(r115["lambda_CMB_kpc"]),
        "lambda_115PeV_Galactic_kpc": float(r115["lambda_Galactic_ISRF_kpc"])
    }


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(main(root))
