#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Master deterministic reproduction script for uhe-photon-cutoff-c1c5 (v1.1.0).
Executes multi-field Breit-Wheeler horizon integration, Eddington thresholds,
40,000-campaign two-observatory Monte Carlo ablation, smooth astrophysical cutoff
analysis, and non-Gaussian detector tail robustness tests.
License: MIT
"""

import os
import sys
import json
import time

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

import breit_wheeler_multifield as bw
import eddington_threshold_tables as edd
import mc_ablation_campaigns as mc
import generalized_cutoffs_and_tails as gen


def main():
    t0 = time.perf_counter()
    res_bw = bw.main(ROOT_DIR)
    res_edd = edd.main(ROOT_DIR)
    res_mc = mc.main(ROOT_DIR)
    res_gen = gen.main(ROOT_DIR)

    assert 410.0 < res_bw["n_CMB_cm3"] < 411.5, "CMB photon density out of CODATA 2022 bounds"
    assert abs(res_edd["E_min_nominal_PeV"] - 114.98) < 0.1, "Nominal C1 threshold mismatch"
    assert res_mc["full_rule_max_false_refutations"] == 0, "Unexpected false refutation in FULL_C1_C5"
    assert res_gen["superexp_z4_rate"] == 0.0, "Unexpected super-exponential leakage at z=4"

    summary = {
        "version": "1.1.0",
        "execution_time_s": round(time.perf_counter() - t0, 2),
        "breit_wheeler_horizon": res_bw,
        "eddington_thresholds": res_edd,
        "monte_carlo_ablation": res_mc,
        "generalized_cutoffs_and_tails": res_gen,
        "unit_checks": "PASSED"
    }
    out_path = os.path.join(ROOT_DIR, "data", "summary_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
