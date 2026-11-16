Reproducing the endpoint validation
==================================
From the repository root, with Python, NumPy, SciPy, mpmath, and Matplotlib:
  python run_updates.py full --output-dir results/updates-full
To redraw the figures and redo the observable audit from supplied samples:
  python run_updates.py quick --output-dir results/updates-quick

These commands copy endpoint_validation/ into a fresh output workspace before
running calculations, so the supplied reference data are not modified. The
low-level reproduce.py script is meant for use inside such a copied workspace; running
it directly in endpoint_validation/ overwrites its numerical reference files.
Generated figures are collected in the selected output directory's figures/.

The wrapper independently refines the two interior reflection conditions,
cross-checks both full interiors using DOP853 without reflection during the
evolution, transfers the refined parameters to the exterior integrator, runs
exterior and endpoint-quadrature refinements, and draws figures/endpoint_scaling.pdf.

Numerical method
The seed is r_+=1,r_-=-1, B^2=V(phi_+), b'_+=0. The exterior equations are
integrated in phi using (r,log b,W=log(R phi'),dlog b/dphi). Endpoint distances
are obtained from direct numerical integrals x=2 integral exp(-W)dphi with
cutoffs30,40,50. Predicted scaling powers and asymptotic tails are NOT used
to locate the endpoint or reconstruct the gap. Reverse accumulation and
expm1 avoid subtractive cancellation. See the manuscript for fit windows
and the JSON report for every run's settings and residuals.

Files
interior/: independent arbitrary-precision reflection matching, full-interior
DOP853 crosscheck, branch values and convergence records.
numerics/: exterior integrator, branch_parameters.json, 1,402 reference samples,
and 12 refinement reports with fitted exponents and ratio checks.
plotting/: compact vector-PDF plot generator. Dashed guides use theoretical
exponents and fit only their normalizations in the stated endpoint window.

Results
The fitted temperature, mass and scalar exponents differ from their analytic
limits by less than3e-10 over10^-12 <= g/S_ext <=10^-8. Reference exterior
Hamiltonian residuals are below6.3e-14. The checks are empirical convergence
evidence, not certified interval bounds. Long raw numbers in JSON do not
assert certification of all displayed digits.

Environments
Numerical exterior runs: Python3.11.14, NumPy2.4.2, SciPy1.17.1, mpmath1.3.0.
Plot generation: Python3.14, NumPy2.3.4, Matplotlib3.10.7.
Exact runtime versions are also recorded in the numerical summary. The
requirements file lists the four packages used by the portable wrapper.

These high-precision products refine the rounded values quoted elsewhere in
the paper; the endpoint subsection of the Supplement reports the refined values.
