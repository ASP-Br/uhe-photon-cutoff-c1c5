#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analytical derivation and Monte Carlo verification of Eddington-corrected energy thresholds
and 5-sigma Poisson background tolerances for sharp UHE photon spectral cutoffs.
License: MIT
"""

import os
import math
import numpy as np
import pandas as pd
from scipy.stats import norm, poisson
from scipy.optimize import brentq

P_5SIGMA = 2.866515718791933e-7


def compute_emin(ec_pev: float, sigma: float, delta: float, gamma: float, z: float) -> float:
    return float(ec_pev * math.exp((gamma - 1.0) * (sigma ** 2) + z * math.hypot(sigma, delta)))


def main(base_dir: str) -> dict:
    ec_pev = 64.0
    grid_rows = []
    for sigma in (0.10, 0.15, 0.20, 0.30):
        for delta in (0.00, 0.10, 0.15):
            for gamma in (2.0, 3.0, 4.0):
                grid_rows.append({
                    "E_c_PeV": ec_pev,
                    "sigma_res": sigma,
                    "delta_scale": delta,
                    "Gamma": gamma,
                    "E_min_z2_97p7pct_PeV": round(compute_emin(ec_pev, sigma, delta, gamma, 2.0), 2),
                    "E_min_z3_99p87pct_PeV": round(compute_emin(ec_pev, sigma, delta, gamma, 3.0), 2),
                    "E_min_z5_PeV": round(compute_emin(ec_pev, sigma, delta, gamma, 5.0), 2),
                })
    pd.DataFrame(grid_rows).to_csv(os.path.join(base_dir, "data", "grade_limiares_eddington.csv"), index=False)

    profiles = [
        ("LHAASO-KM2A_optimistic", 0.13, 0.07, 3.0),
        ("Nominal_Reference_C1", 0.15, 0.10, 3.0),
        ("Pierre_Auger_Infill_SD", 0.15, 0.14, 3.0),
        ("LHAASO-KM2A_conservative", 0.18, 0.10, 3.0),
        ("Wide_Resolution_Array_Carpet3_TAIGA", 0.25, 0.12, 3.0),
    ]
    prof_rows = []
    for name, sig, dl, gam in profiles:
        prof_rows.append({
            "detector_profile": name,
            "sigma_res": sig,
            "delta_scale": dl,
            "Gamma": gam,
            "E_min_z3_PeV": round(compute_emin(ec_pev, sig, dl, gam, 3.0), 1),
            "E_min_z5_PeV": round(compute_emin(ec_pev, sig, dl, gam, 5.0), 1),
        })
    pd.DataFrame(prof_rows).to_csv(os.path.join(base_dir, "data", "perfis_observatorios_emin.csv"), index=False)

    bg_rows = []
    for n_cand in (1, 2, 3, 4, 5):
        b_max = float(brentq(lambda b: poisson.sf(n_cand - 1, b) - P_5SIGMA, 1e-12, 50.0))
        bg_rows.append({"n_candidates": n_cand, "b_max_5sigma": float(f"{b_max:.4e}")})
    pd.DataFrame(bg_rows).to_csv(os.path.join(base_dir, "data", "tolerancia_poisson_5sigma.csv"), index=False)

    rng = np.random.default_rng(20261220)
    sig_mc, gam_mc = 0.15, 3.0
    emin_nom = compute_emin(ec_pev, 0.15, 0.10, 3.0, 3.0)
    ln_e_true = math.log(10.0) + rng.exponential(1.0 / (gam_mc - 1.0), size=2_500_000)
    ln_e_rec = ln_e_true + rng.normal(0.0, sig_mc, size=ln_e_true.size)
    window = np.abs(ln_e_rec - math.log(emin_nom)) < 0.015
    p_mc = float(np.mean(ln_e_true[window] > math.log(ec_pev)))
    p_ana = float(norm.cdf((math.log(emin_nom / ec_pev) - (gam_mc - 1.0) * (sig_mc ** 2)) / sig_mc))

    return {
        "E_min_nominal_PeV": round(emin_nom, 2),
        "posterior_MC_check": round(p_mc, 6),
        "posterior_analytic_check": round(p_ana, 6),
        "window_sample_size": int(np.sum(window))
    }


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(main(root))
