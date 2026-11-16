Endpoint and fold controls for Entropy Products and the Extremal Limit That Never Comes

These modules build on the scientific_code/ calculations. They implement
large-|epsilon| endpoints in the separated reflection approximation, smooth-equation branch continuation and the
four-node fold, and supply Letter Figure 1.
Conventions: charges squared (rho,1), couplings (s,-rho*s), phi0=0, and autonomous
coordinate separation d=2. Endpoint formulas describe separated exponential
reflections; the finite-epsilon curves solve the smooth field equations.

RUN FROM THE REPOSITORY ROOT
  python run.py --mode endpoints
This recomputes formulas, all 204 asymmetric samples and independent controls,
then plots Figure 1 using those fresh results.

Individual steps:
  python -m endpoint_controls.generate_branches branches
  python -m endpoint_controls.generate_branches validate
  python -m endpoint_controls.generate_branches all --output-dir results/endpoint_controls
  python figure_scripts/plot_product_branches.py
  python figure_scripts/plot_product_branches.py --data-dir results/endpoint_controls

The branch generator defaults to repository/results/endpoint_controls/.
The plotter defaults to supplied reference_data/ and writes the PDF to
repository/results/figure_scripts/product_branches.pdf. --data-dir and --output
allow explicit paths. Fresh runs do not modify the supplied reference data.
Do not use -O or PYTHONOPTIMIZE: scientific assertions must remain enabled.
Dependencies are inherited from the root requirements.txt.

FILES AND DATA
endpoints.py implements the angular condition, momentum balance and entropy
product using exactly n+1 alternating reflections. It includes closed two-node
expressions and needs no finite-impact-parameter extrapolation.

generate_branches.py solves the smooth equations with DOP853. The two- and
four-node branches use reflection at the metric maximum; the three-node unequal
coupling branch uses full-interval matching. Independent full-interval checks test
the even branches, the endpoint samples and the fixed-coupling pair.

plot_figure.py is the sole implementation of the current Figure 1, called by
figure_scripts/plot_product_branches.py. It reads the shared symmetric data in
figure_scripts/figure_data/branch_trace.csv, avoiding a duplicate input copy.
Diamonds mark separated reflection endpoint predictions; open circles mark Reissner-Nordstrom limits.
The star marks the fixed-theory example (sqrt(7),-2sqrt(7)). The fold panel
shows the two distinct products at nu=3.85.

inputs/ contains three asymmetric seed tables. Their epsilon and nu values
identify the shooting seeds; their eta values do not enter the integrations
or figure. reference_data/ contains the computed
CSV tables and validation records, covered by the root MANIFEST.sha256.
The 204 asymmetric rows comprise 58 (rho=2,n=2), 29 (rho=2,n=3), and
117 (rho=3,n=4); extra samples
resolve the fold. The figure uses the epsilon<0 side of the n=4 branch.

VALIDATION
DOP853 uses rtol=1e-13, atol=1e-15, normalized initial time -25, and full-interval
tail potential 1e-24. Root matching uses xtol=2e-13 and rtol=2e-14.
Rows record residuals, energy error, node count and tolerance. Checks include
full-interval integration, repeated tolerances, symmetric n=3,...,7 endpoints,
exact two-node formulas and a search for the finite-epsilon fold.

At rho=3, nu=3.85, charges squared (3,1):
  epsilon=-0.144697037796, eta=0.998206836831;
  epsilon=-0.859702984757, eta=1.034173460486.
The fold is at epsilon=-0.3794362141, nu=3.7735199756, eta=0.9910842552.
These compare fixed charges and couplings; equal mass or asymptotic modulus
has not been imposed. Numerical errors and environment details are recorded
in the validation JSON files and the top-level packaging validation record.

The endpoint formulas alone do not establish global continuation or absence
of folds. Each computed row has finite epsilon; the scalar-divergent endpoint
is a singular limiting configuration. The symmetric e^4/64 and two-node limit 4
characterize their respective endpoint sequences.

The root LICENSE file (MIT) covers this directory.
