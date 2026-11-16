(U, phi) PARTICLE-PICTURE FIGURES (Supplement, section "Branch endpoints and folds")

Between the horizons, dr/dtau = R and U = (1/2) log(-a^2) turn the radial equations into the
motion of a particle in the (U, phi) plane with potential W = sum_a Q_a^2 exp(2U + alpha_a phi).
The particle enters from the outer horizon with velocity (Delta, 0) at phi = phi_0 + epsilon and
leaves with U = -v tau + O(1), phi = w tau + O(1). The inner horizon is regular when w = 0, and
-w/(2 Delta) is the coefficient of the inner-horizon logarithm.

  uphi_tuning.pdf       (label sm:fig-tuning)       Paths of the Letter's excess example
                        (alpha_1, alpha_2) = (sqrt7, -2 sqrt7), (Q_1^2, Q_2^2) = (2, 1), at
                        epsilon = 0.2, 0.4428 (regular) and 1; and w(epsilon) for couplings
                        (s, -2s) at six values of nu.
  uphi_reflections.pdf  (label sm:fig-reflections)  One exact single-exponential reflection;
                        regular three-node symmetric solutions at epsilon = 0.5, 1, 2, 4
                        approaching the separated-reflection construction at
                        alpha_inf = 2 cot(pi/8); and the unfolding that fixes alpha_inf.

Usage, from the repository root:
  .venv/bin/python uphi_figures/plot_uphi_figures.py
  .venv/bin/python uphi_figures/plot_uphi_figures.py --output-dir results/uphi_figures

The script is self-contained (numpy, scipy, matplotlib) and integrates the autonomous equations
itself with DOP853 (rtol 1e-12, atol 1e-14); it takes about 20 s. It writes the two PDFs and
uphi_figures_metadata.json, which records every number quoted in the captions. It asserts the
reference values quoted in the Supplement (regular epsilon = 0.44279366227 and
eta = 1.02205318802 for the excess example; nu_inf = 2.950631 and eta_inf = 0.96367 for n = 3;
the epsilon = 4 three-node sample against figure_scripts/figure_data/branch_trace.csv).

reference_data/uphi_figures_metadata.json is the metadata from the run that produced the
reference PDFs in paper_figures/.

Typography: text is set with LaTeX when available (needs latex and the cm-super fonts), and
with Matplotlib's Computer Modern mathtext otherwise; see figure_scripts/figure_style.py.
Set ENTROPY_PRODUCTS_NO_TEX=1 to force the fallback.
