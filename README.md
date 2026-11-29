# Entropy products and the extremal limit that never comes: code and data

Code, reference data and figure scripts for the paper *Entropy Products and the
Extremal Limit That Never Comes* by Kevin Goldstein, Vishnu Jejjala and Suresh Nampuri
([arXiv:2611.26628](https://arxiv.org/abs/2611.26628)).

The calculations concern Einstein–Maxwell–dilaton black holes with two regular
horizons whose entropy product differs from the square of the extremal entropy:
tuned regular branches at fixed coupling, their large-|ε| endpoints and folds,
returns through integer coupling indices, the exterior families and their
endpoints, and the interior motion in the (U, φ) plane.

## Setup

The calculations were validated with Python 3.14 and the versions pinned in
[requirements.txt](requirements.txt). From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scientific_code/manifest.py --root .   # verify checksums
```

On Windows use `.venv\Scripts\python.exe`. Run scientific checks without `-O`.

Figures are typeset with LaTeX when `latex` and the cm-super fonts are installed
(Debian/Ubuntu: `apt install cm-super`; TeX Live: `tlmgr install cm-super type1cm`),
and with Matplotlib's Computer Modern mathtext otherwise; see
[figure_scripts/figure_style.py](figure_scripts/figure_style.py).

## Reproducing the figures

All outputs go to `results/`; the reference PDFs used in the paper are in
[paper_figures/](paper_figures/). [REPRODUCING.txt](REPRODUCING.txt) maps every
figure and table to its data and command.

| Figure | File | Command |
| --- | --- | --- |
| Letter Fig. 1 | `product_branches.pdf` | `python figure_scripts/plot_product_branches.py` |
| Supplement S1 | `deficit.pdf` | `python figure_scripts/plot_deficit.py` |
| S2, S6, S10 | `scalar_profile.pdf`, `amplitude_example.pdf`, `families.pdf` | `python figure_scripts/plot_supplement_figures.py` |
| S3, S4 | `uphi_tuning.pdf`, `uphi_reflections.pdf` | `python uphi_figures/plot_uphi_figures.py` |
| S5 | `fold_return.pdf` | `python figure_scripts/plot_integer_return.py` |
| S7, S8, S9 | `endpoint_scaling.pdf`, `temperature_scales.pdf`, `cold_family.pdf` | `python run_updates.py` |

These plot from supplied reference data, except the (U, φ) figures, whose script
integrates the equations itself (about 20 s). LaTeX-rendered PDFs are not
byte-identical between runs, because embedded font subsets carry random tags.

## Recomputing the data

```sh
# Endpoint, cold-family and Gibbons–Maeda calculations, in a fresh workspace
.venv/bin/python run_updates.py full --output-dir results/updates-full

# Exact-rational checks of the endpoint algebra (standard library only)
.venv/bin/python endpoint_validation/analytic/check_endpoint_algebra.py

# Branch, endpoint and integer-return calculations, and the symbolic checks
.venv/bin/python run.py --mode full --list
.venv/bin/python run.py --mode endpoints
.venv/bin/python run.py --mode integers
```

`run_updates.py` copies `endpoint_validation/` into a fresh output directory,
records the environment, input hashes and timings in `run_report.json`, and
checks that the supplied reference data are unchanged. Full mode repeats the
fixed examples and their convergence checks; it is not a scan of all branches.
Some symbolic and numerical tasks in `run.py` are expensive; see
[scientific_code/docs/REPRODUCING.md](scientific_code/docs/REPRODUCING.md).

Numerical refinement spreads are empirical diagnostics, not certified error
bounds. The Gibbons–Maeda checks test observable consequences of the scaled
exterior limit; convergence of the metric is shown analytically in the paper.

## Repository layout

| Path | Contents |
| --- | --- |
| `scientific_code/` | Core numerical and symbolic calculations, with their own documentation, data and validation. |
| `endpoint_controls/` | Large-|ε| endpoint formulas, branch continuation, folds, and reference data. |
| `integer_controls/` | Returns through integer ν, an independent integrator, and reference data. |
| `endpoint_validation/` | Interior matching, exterior endpoint scaling, cold-family continuation, Gibbons–Maeda checks, endpoint algebra. |
| `uphi_figures/` | The (U, φ) particle-picture figures. |
| `figure_scripts/` | Figure scripts, shared inputs and figure typography. |
| `paper_figures/` | Reference PDFs of all figures in the paper. |
| `tests/` | Tests of the runners and figure code (`python -m pytest tests`). |
| `validation/` | Logs of the integration and integer-return validation runs. |
| `run.py`, `run_updates.py` | Command-line runners. |

## Citation and license

If you use this code or data, please cite the paper:
K. Goldstein, V. Jejjala and S. Nampuri, *Entropy Products and the Extremal Limit
That Never Comes*, [arXiv:2611.26628](https://arxiv.org/abs/2611.26628).
The same reference is in [CITATION.cff](CITATION.cff), and GitHub's
"Cite this repository" button gives it in APA and BibTeX form.
The code is released under the [MIT License](LICENSE).
