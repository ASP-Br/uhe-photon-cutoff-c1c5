# Controlling Eddington Bias and Multi-Field $\gamma\gamma$ Attenuation in Searches for Sharp and Smooth PeV–EeV Photon Spectral Cutoffs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25442805.svg)](https://doi.org/10.5281/zenodo.25442805)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](environment.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ASP-Br/uhe-photon-cutoff-c1c5/blob/main/notebooks/quick_screening_colab.ipynb)

**Author:** Albert Santos Peneluc ([ORCID: 0009-0002-1623-8235](https://orcid.org/0009-0002-1623-8235)) — Independent Researcher, Sorocaba, Brazil.

Open-source numerical suite, command-line screening tool, pre-registered Monte Carlo datasets (`40,000` campaigns/scenario), and compiled LaTeX manuscript for testing sharp and smooth astrophysical spectral cutoffs ($E^{-\Gamma}\exp[-(E/E_c)^\alpha]$) in ultra-high-energy (UHE, $10\text{--}200\,\text{PeV}$) photon searches under Eddington bias, systematic energy-scale uncertainty, non-Gaussian detector resolution tails, hadronic misidentification, and multi-field Breit–Wheeler $\gamma\gamma \to e^+e^-$ attenuation.

---

## Key Methodological Results (v1.1.0)

1. **Universal Dimensionless Threshold Scaling ($C_1$):**
   For any cutoff energy $E_c$, steep differential spectral index $\Gamma$, log-normal resolution $\sigma$, and scale uncertainty $\delta$, ensuring posterior confidence $\ge \Phi(z)$ that $E_{\text{true}} > E_c$ requires the dimensionless inflation factor:
   $$\frac{E_{\min}(z)}{E_c} = \exp\!\left[(\Gamma - 1)\sigma^2 + z\sqrt{\sigma^2 + \delta^2}\right]$$
   At the nominal detector profile ($\sigma = 0.15, \delta = 0.10, \Gamma = 3$), $E_{\min}/E_c = 1.796$ ($z=3$), $2.151$ ($z=4$), and $2.576$ ($z=5$), corresponding to $115.0$, $137.7$, and $164.9\,\text{PeV}$ for $E_c = 64\,\text{PeV}$.

2. **Two-Observatory Ablation (`40,000` campaigns/scenario):**
   - **Full $C_1\text{--}C_5$ ($z=3$):** $0/40{,}000$ false refutations across $r_{\text{misID}} \in \{10^{-5}, 10^{-6}, 10^{-7}\}$ (one-sided $95\%$ Clopper–Pearson bound $7.49 \times 10^{-5}$), with $95.5\%\text{--}97.5\%$ power at $N_\gamma = 1000$ ($0.4\%\text{--}8.7\%$ at $N_\gamma = 100$).
   - **Ablation $A_1$ (no Eddington/scale shift):** Type-I error jumps to $30.4\%\text{--}63.1\%$; **Naive rule:** $97.2\%\text{--}98.6\%$.

3. **Smooth PeVatron Cutoffs & Non-Gaussian Detector Tails:**
   - Under a radiation-reaction-limited super-exponential cutoff ($\exp[-(E/E_c)^2]$), $z=3$ yields $0.050\%$ triggers (`20/40,000`), dropping to **`0/40,000` (`0.000%`) at $z = 4$** while preserving $90.2\%$ power on an unbroken $E^{-3}$ spectrum.
   - Under a diffusive-shock exponential cutoff ($\exp(-E/E_c)$), genuine post-$E_c$ tail photons trigger $6.00\%$ of campaigns at $z=3$, reduced by nearly an order of magnitude to **$0.62\%$ at $z = 4$** and $0.36\%$ at $z = 5$.
   - Under non-Gaussian heavy-tail detector contamination ($\sigma_{\text{tail}} = 0.45 = 3\sigma$, up to $10\%$ outliers), $z = 4$ maintains **`0/40,000` false refutations**. Even under extreme $4\sigma$ outliers ($\sigma_{\text{tail}} = 0.60$, $5\%$ contamination), $z = 4$ keeps Type-I error at $0.003\%$ (`1/40,000`).

4. **Multi-Field Breit–Wheeler Horizon (CMB + Galactic ISRF + Radio CRB):**
   In the $64\text{--}115\,\text{PeV}$ decision window, adding Galactic ISRF and extragalactic radio backgrounds shifts $\lambda_{\gamma\gamma}$ by $< 1.4\%$ ($37.71\text{--}58.69\,\text{kpc}$ vs. $38.21\text{--}59.42\,\text{kpc}$ CMB-only), whereas ISRF reduces $\lambda_{\gamma\gamma}$ by $17.1\%$ at $0.5\,\text{PeV}$ and ARCADE 2 suppresses $\lambda_{\gamma\gamma}$ by $\sim 5\times$ at $50\,\text{EeV}$.

---

## Quickstart & CLI Screening Calculator

```bash
pip install -r requirements.txt

# Reproduce all tables, 40,000-campaign Monte Carlo runs, and publication figures
python run_all.py

# Screen any custom observatory parameters (E_c, sigma, delta, Gamma, z)
python src/cutoff_cli.py --ec 64 --sigma 0.15 --delta 0.10 --gamma 3.0 --z 4.0
```

Compatible with NumPy 1.x and NumPy 2.x (`np.trapezoid` with fallback to `np.trapz`).

## Interactive Notebook (Google Colab)

Click the **Open in Colab** badge above, or open `notebooks/quick_screening_colab.ipynb` in any Jupyter environment. It downloads release v1.1.0, computes C1–C3 for any detector profile with `screen(...)` from `src/cutoff_cli.py`, provides sliders for $(E_c, \sigma, \delta, \Gamma, z)$, and tabulates $E_{\min}/E_c$ for several detectors side by side.

```python
import sys; sys.path.insert(0, "src")
from cutoff_cli import screen
screen(ec=64, sigma=0.15, delta=0.10, gamma=3.0, z=4.0)
```

## Citation

If you use this code or data, please cite the Zenodo record: v1.1.0 is DOI [10.5281/zenodo.25444810](https://doi.org/10.5281/zenodo.25444810); all versions resolve via the concept DOI [10.5281/zenodo.25442805](https://doi.org/10.5281/zenodo.25442805) or use the "Cite this repository" button generated from `CITATION.cff`.

## License

MIT — see [LICENSE](LICENSE).
