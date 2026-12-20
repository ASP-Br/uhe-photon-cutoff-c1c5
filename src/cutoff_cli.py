#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command-line calculator for C1-C3 ultra-high-energy photon spectral cutoff screening.
Example:
    python src/cutoff_cli.py --ec 64 --sigma 0.15 --delta 0.10 --gamma 3.0 --z 3.0
The same calculation is available from Python as ``screen(...)``.
License: MIT
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breit_wheeler_multifield import blackbody_density, graybody_normalized, cosmic_radio_density, mean_free_path_kpc  # noqa: E402

P_5SIGMA = 2.866515718791933e-7


def screen(ec: float = 64.0, sigma: float = 0.15, delta: float = 0.10, gamma: float = 3.0,
           z: float = 3.0, n_cand: int = 2) -> dict:
    """Return the C1 threshold, C2 background budget and C3 gamma-gamma horizon for one detector profile."""
    ratio = math.exp((gamma - 1.0) * (sigma ** 2) + z * math.hypot(sigma, delta))
    e_min = ec * ratio
    b_max = float(brentq(lambda b: poisson.sf(n_cand - 1, b) - P_5SIGMA, 1e-12, 50.0))

    eps = np.logspace(-10, 1.2, 1600)
    mu = np.linspace(-1.0, 1.0, 201)
    n_cmb = blackbody_density(eps, 2.7255)
    n_isrf = graybody_normalized(eps, 30.0, 0.25) + graybody_normalized(eps, 250.0, 0.05) + graybody_normalized(eps, 4000.0, 0.40)
    n_crb = cosmic_radio_density(eps, "arcade2")

    lam_gal = mean_free_path_kpc(e_min, eps, mu, n_cmb + n_isrf)
    lam_ext = mean_free_path_kpc(e_min, eps, mu, n_cmb + n_crb)

    return {
        "input": {"ec": ec, "sigma": sigma, "delta": delta, "gamma": gamma, "z": z, "n_cand": n_cand},
        "C1_dimensionless_multiplier": round(ratio, 4),
        "C1_E_min_PeV": round(e_min, 2),
        "C2_b_max_5sigma": float(f"{b_max:.4e}"),
        "C3_lambda_Galactic_kpc_at_Emin": round(lam_gal, 2),
        "C3_lambda_Extragal_ARCADE2_kpc_at_Emin": round(lam_ext, 2),
        "C3_survival_GC_8p2kpc": round(math.exp(-8.2 / lam_gal), 4),
        "C3_survival_LMC_50kpc": round(math.exp(-50.0 / lam_ext), 4),
        "C3_survival_M31_780kpc": float(f"{math.exp(-780.0 / lam_ext):.3e}"),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute Eddington-corrected E_min, 5-sigma background budget, and multi-field gamma-gamma horizon.")
    parser.add_argument("--ec", type=float, default=64.0, help="Hypothesized cutoff energy E_c in PeV (default: 64.0)")
    parser.add_argument("--sigma", type=float, default=0.15, help="Event log-energy resolution sigma_lnE (default: 0.15)")
    parser.add_argument("--delta", type=float, default=0.10, help="Systematic energy-scale uncertainty delta (default: 0.10)")
    parser.add_argument("--gamma", type=float, default=3.0, help="Differential spectral index Gamma (default: 3.0)")
    parser.add_argument("--z", type=float, default=3.0, help="Posterior normal quantile z (default: 3.0; use 4.0 for smooth/heavy-tail robustness)")
    parser.add_argument("--n-cand", type=int, default=2, help="Number of candidate events above E_min for C2 budget (default: 2)")
    args = parser.parse_args()
    print(json.dumps(screen(args.ec, args.sigma, args.delta, args.gamma, args.z, args.n_cand), indent=2))


if __name__ == "__main__":
    main()
