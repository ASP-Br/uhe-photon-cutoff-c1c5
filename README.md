# Controlling Eddington Bias and Multi-Field $\gamma\gamma$ Attenuation in Searches for Sharp PeV–EeV Photon Spectral Cutoffs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25442806.svg)](https://doi.org/10.5281/zenodo.25442806)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](environment.yml)

Open-source numerical suite, pre-registered Monte Carlo ablation datasets, and LaTeX manuscript for testing sharp spectral cutoffs in ultra-high-energy (UHE, $10\text{--}200\,\text{PeV}$) photon searches against log-normal energy migration (Eddington bias), systematic energy-scale uncertainties, hadronic air-shower misidentification, and multi-component Breit–Wheeler $\gamma\gamma \to e^+e^-$ attenuation.

---

## Key Methodological Results

1. **Analytical Eddington- & Scale-Corrected Threshold ($C_1$):**
   For a steep power-law differential spectrum $dN/dE \propto E^{-\Gamma}$ ($\Gamma \approx 3$), log-normal energy resolution $\sigma$, and fractional energy-scale uncertainty $\delta$, ensuring a posterior probability $\ge \Phi(z)$ that $E_{\text{true}} > E_c$ requires:
   $$E_{\min}(z) = E_c \exp\!\left[(\Gamma - 1)\sigma^2 + z\sqrt{\sigma^2 + \delta^2}\right]$$
   At a benchmark cutoff $E_c = 64\,\text{PeV}$ ($\sigma = 0.15, \delta = 0.10, \Gamma = 3, z = 3$), $E_{\min} = 115.0\,\text{PeV}$ ($114.98\,\text{PeV}$ exact).

2. **Two-Observatory Monte Carlo Validation & Ablation ($40{,}000$ campaigns/scenario):**
   - **Full $C_1\text{--}C_5$ Rule:** $0/40{,}000$ false refutations across all tested hadron misidentification rates ($r_{\text{misID}} \in \{10^{-5}, 10^{-6}, 10^{-7}\}$, one-sided $95\%$ Clopper–Pearson upper bound $7.49 \times 10^{-5}$), achieving $95.5\%\text{--}97.5\%$ statistical power when $N_\gamma(>10\,\text{PeV}) = 1000$ ($0.4\%\text{--}8.7\%$ in the flux-starved $N_\gamma = 100$ regime).
   - **Ablation $A_1$ (removing Eddington/scale shift):** Type-I false refutation rises to $30.4\%\text{--}63.1\%$.
   - **Naive Rule ($E_{\text{rec}} > 64\,\text{PeV}$):** Type-I false refutation reaches $97.2\%\text{--}98.6\%$ at $N_\gamma = 1000$.

3. **Multi-Field Breit–Wheeler $\gamma\gamma$ Horizon (CMB + Galactic ISRF + Radio CRB):**
   - Minimum mean free path on the CMB ($T = 2.7255\,\text{K}$, CODATA 2022): $\lambda_{\min} = 7.07\,\text{kpc}$ near $2.2\,\text{PeV}$ ($6.85\,\text{kpc}$ including Galactic ISRF).
   - Across $64\text{--}115\,\text{PeV}$, adding Galactic ISRF and extragalactic radio backgrounds (minimal CRB and ARCADE 2 upper limit) alters $\lambda_{\gamma\gamma}$ by $< 1.4\%$ ($37.71\,\text{kpc}$ vs. $38.21\,\text{kpc}$ at $64\,\text{PeV}$), confining genuine astrophysical sources to the Milky Way ($\sim 80.5\%$ survival at $8.2\,\text{kpc}$) and Magellanic Clouds ($\sim 27.0\%$ at $50\,\text{kpc}$; $\sim 1.35 \times 10^{-9}$ from M31).
   - Galactic ISRF reduces $\lambda_{\gamma\gamma}$ by $17.1\%$ at $0.5\,\text{PeV}$, whereas the ARCADE 2 radio background dominates above $\sim 5\,\text{EeV}$ (reducing $\lambda_{\gamma\gamma}$ by $\sim 5\times$ at $50\,\text{EeV}$).

---

## Repository Structure

```text
uhe-photon-cutoff-c1c5/
├── README.md                              # Documentation and reproduction instructions
├── LICENSE                                # MIT License
├── CITATION.cff                           # Native GitHub / BibTeX citation metadata
├── .zenodo.json                           # Automated Zenodo DOI release metadata
├── .gitignore                             # Excludes cache and build artifacts
├── environment.yml                        # Conda reproducible environment
├── requirements.txt                       # Pip package dependencies
├── run_all.py                             # Deterministic master reproduction runner
├── MANIFESTO_SHA256.json                  # SHA-256 checksums for all repository files
├── src/
│   ├── breit_wheeler_multifield.py        # Exact Breit-Wheeler QED horizon (CMB + ISRF + CRB)
│   ├── eddington_threshold_tables.py      # Analytical & MC posterior thresholds + Poisson 5-sigma budget
│   └── mc_ablation_campaigns.py           # Vectorized 40,000-campaign Monte Carlo ablation suite
├── data/
│   ├── preregistration_pub01.json         # Fixed simulation parameters and random seeds
│   ├── horizonte_gamma_gamma_multicampo.csv
│   ├── grade_limiares_eddington.csv
│   ├── perfis_observatorios_emin.csv
│   ├── tolerancia_poisson_5sigma.csv
│   ├── simulacao_mc_ablacao_40k.csv
│   └── summary_metrics.json               # Master verification output
├── figures/
│   ├── fig1_horizonte_gg_multicampo.pdf   # Publication vector figure (horizon & survival)
│   ├── fig1_horizonte_gg_multicampo.png
│   ├── fig2_ablacao_edd_falsa_refutacao.pdf # Publication vector figure (Type-I error & power)
│   └── fig2_ablacao_edd_falsa_refutacao.png
└── paper/
    ├── main.tex                           # Complete LaTeX manuscript (pdflatex / arXiv ready)
    ├── references.bib                     # BibTeX bibliography
    └── main.pdf                           # Compiled manuscript (pdflatex + bibtex)

```

---

## Quickstart & Deterministic Reproduction

```bash
pip install -r requirements.txt
python run_all.py
```

Running `python run_all.py` regenerates every CSV table in `data/`, both vector PDFs/PNGs in `figures/`, and executes built-in unit assertions verifying CODATA 2022 invariants (n_CMB = 410.738 cm^-3, E_min = 114.98 PeV, and 0/40,000 false refutations under FULL_C1_C5).

## Compiling the Manuscript

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Citation

If you use this code or data, please cite the Zenodo record (DOI: [10.5281/zenodo.25442806](https://doi.org/10.5281/zenodo.25442806)) or use the "Cite this repository" button generated from `CITATION.cff`.

## Author

Albert Santos Peneluc — Independent Researcher, Sorocaba, Brazil — ORCID [0009-0002-1623-8235](https://orcid.org/0009-0002-1623-8235)

## License

MIT — see [LICENSE](LICENSE).
