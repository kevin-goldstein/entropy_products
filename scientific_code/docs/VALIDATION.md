# Validation records and scope

This page lists the recorded validation runs for the supplied reference data,
with their dates and task selections.

The reference data were produced with CPython 3.14.3 on macOS arm64 with
NumPy 2.4.4, SciPy 1.17.1, SymPy 1.14.0, mpmath 1.4.1 and Matplotlib 3.10.8.
Each runner record includes its own machine-readable environment. No Sage API
or python-flint dependency is required.

Paths in this document are relative to `scientific_code/`. Supplied records
live in `validation/reference/`; fresh runs write to `results/validation/`.
Machine-specific paths are normalized; see
[validation/README.md](../validation/README.md).

## Complete runs (11 November 2026)

Every task in the runner except `higher_modes` was executed on 11 November 2026
under CPython 3.13 on Linux x86-64 (NumPy 2.5.3, SciPy 1.18.1, SymPy 1.14.0,
mpmath 1.3.0, Matplotlib 3.11.2), with fresh output directories:

| Selection | Result | Wall time | Reference record |
| --- | --- | --- | --- |
| Quick mode | 19 tasks passed | 137.1 s | `validation/reference/quick/summary.json` |
| Standard mode | 28 tasks passed | 222.7 s | `validation/reference/standard/summary.json` |
| Continuation tasks (`klr_continuation`, `continued_bvp`) | 2 tasks passed | 8.6 s | `validation/reference/continuation/summary.json` |

The exact `higher_modes` table has its record in
`data/generated/higher_modes/provenance.json`. The central values under
*Numerical and exact controls* were reproduced in this environment to within
`1e-12`. All 12 runner and output-path tests passed.

## Earlier selections

| Date | Selection | Result | Wall time | Reference record |
| --- | --- | --- | --- | --- |
| 2 Nov 2026 | Branch trace, fixed-coupling control and branch figure | 3 tasks passed | 64.818 s | `validation/reference/fixed_coupling/summary.json` |
| 2 Nov 2026 | Runner tests | 8 tests passed | See log | `validation/reference/fixed_coupling_runner/test_runner.log` |
| 2 Nov 2026 | Four plots and numerical-regime summary | 5 tasks passed | 19.604 s | `validation/reference/paper_outputs/summary.json` |
| 2 Nov 2026 | Deficit inset layout | 1 task passed | See summary | `validation/reference/deficit_layout/summary.json` |
| 25 Oct 2026 | Orbit figure and optional export | 1 task passed | 15.026 s | `validation/reference/figure_export/summary.json` |
| 25 Oct 2026 | Runner failure handling and figure copying | 8 tests passed | 0.313 s | `validation/reference/runner_analytic_controls/test_runner.log` |
| 24 Oct 2026 | Runner failure handling | 6 tests passed | 0.268 s | `validation/reference/runner/test_runner.log` |
| 24 Oct 2026 | Core regression guards | 1 task passed | 1.130 s | `validation/reference/selected/summary.json` |

All listed selections had zero failures.

Timings include process startup and, for plotting, a fresh temporary Matplotlib
cache. They are measurements, not performance guarantees. Selections overlap
and must not be added to count independent scientific validations. PASS-marker
totals exclude uncounted assertions. The summaries contain per-task exit codes,
timings and marker counts.

## Fixed-coupling branches

The trace contains 225 samples: 45 positive amplitudes from 0.05 through 6 for
each node number 3–7. Every point has the intended full scalar node count and a
strict numerical entropy-product deficit. The largest absolute energy residual
is `5.15e-12`; the largest amplitude-normalized center matching residual is
`8.50e-11`. Consecutive sampled nu and eta values decrease in the retained run.
This discrete trend is not a global monotonicity proof; roundoff-scale reversals
can arise on nearly flat tails with looser root tolerances.

Three settings, `(T, rtol) = (16,1e-11), (18,2e-12), (20,3e-14)`, were compared
at amplitude 6. The largest spreads are `3.44e-12` in nu and `1.89e-9` in eta.
These are empirical spreads, not rigorous error bounds. Rounded finest-setting
results are:

| Scalar nodes | nu at phi_plus=6 | Deficit 1-eta |
| --- | --- | --- |
| 3 | 2.950631 | 3.6330% |
| 4 | 3.881127 | 6.3207% |
| 5 | 4.801548 | 8.1676% |
| 6 | 5.716216 | 9.4633% |
| 7 | 6.627292 | 10.4021% |

At fixed nu=2.99, the finest solve gives `phi_plus=0.34680368180891` and
`eta=0.998934679598087`. The amplitude-0.2 reference point and inverse
fixed-coupling solve agree with the separate radial shooting/collocation
implementations. Exact A2 controls at amplitudes 0.2, 1, 3 and 6 have maximum
`abs(eta-1)` of `1.07e-13`.

For each nu in `2.5, 2.9, 2.99, 3.01, 3.5`, 128 positive amplitudes in
`[0.005,6]` were sampled for each center parity condition. Only the nu=2.99 odd
condition has a detected sign-changing root, with three scalar nodes. Absence
of a detected bracket does not exclude tangent roots, close pairs, larger
amplitudes or nonreversible solutions. These finite samples do not certify
limiting couplings or maximum deficits. That selection did not scan unequal
exponential couplings or higher-mode window overlap; unequal couplings are
documented below.

The higher-mode exact script and twenty-row rational table give independent
checks of the cubic projection and quartic metric response for n=1,...,20.
The run record is in `data/generated/higher_modes/provenance.json`. The
`higher_modes` task is available explicitly and in full mode.

## Numerical and exact controls

Central reference values:

| Quantity | Value |
| --- | --- |
| Collocation coupling | 4.893760362084041 |
| Collocation normalized entropy product | 0.9998599664739966 |
| Half-interval coupling | 4.893760362084386 |
| Half-interval normalized entropy product | 0.9998599664742153 |
| Exact quartic deficit coefficient | 96/1001 |
| Exterior critical outer radius | 4.203969175802427 |
| Exterior gap infimum in units of S_ext | 8.723529569403414 |
| Minimum normalized mass | 3.409746303411836 |
| Maximum normalized outer temperature | 0.013217923028129451 |

The next coefficients are `d4 = -38719078400/323969969323` in `3-nu` and
`eta6 = 51807744/231175945`; the SymPy control obtains the entropy coefficient
from the coupling law. The exact B2 control checks all reduced
equations, the constraint and endpoint identity, and compares a separate IVP
at two tolerances; it does not validate the symmetric BVP implementation at
unequal couplings.

The translation control checks the map, constraint, force weights and charges,
including axionic mixing, and a singular magnetic-dilaton endpoint example.
These identities do not replace the analytic regular-collar argument or
classify generic singular interiors. The entropy Hessian control uses fresh
BVP profiles, endpoint-order and quadrature refinements, charge-preserving
finite differences and stationary first variations. The opposite P1/P4 signs
identify a saddle of the static functional, not Lorentzian dynamical stability.

The orbit's smallest plotting sample, `(B-Bcrit)/Bcrit=1e-10`, was compared
between outer launch cutoffs `1e-6` and `1e-7`; relative changes were `1.27e-6`
in mass and `2.12e-7` in temperature. See
`validation/reference/runner/orbit_plot_tail_check.json`.

The numerical-regime summary derives area hierarchies and stronger gap bounds
from accepted data and compares the actual radial/autonomous overlap; it does
not solve new interior ODEs. The orbit plot recomputes its trajectory from a
fresh seed. The other figure tasks read data. All four figures were rendered
and inspected on 2 November 2026; the family-domain figure is a
schematic, not an independent solution scan.

## Runner and integrity checks

Runner regressions use disposable programs to test nonzero exits, active
assertions, timeouts, `[FAIL]` markers, output routing, task listing and figure
copying. Run `python3 -m unittest discover -s tests -v` for the current runner
and output-path tests. The checksum utility was tested on
disposable files: unchanged files verified, while changed, missing and unlisted
files failed. Results are in
`validation/reference/runner/manifest_checks.json`.

Run `python3 manifest.py` to verify the files. Fresh calculations under the
ignored `results/` do not change them. After deliberately changing sources,
reference data or metadata, regenerate with `python3 manifest.py --write`.

See [CALCULATIONS.md](CALCULATIONS.md) for the distinction among analytic
arguments, independent numerical methods and regression guards.

## Unequal couplings

Five selected tasks passed in 49.599 s: asymmetric_excess,
asymmetric_collocation, asymmetric_branch_check, plot_branches and plot_excess.
All 12 runner/path tests passed. Logs and exact task selections are in
`validation/excess/`. This selection is not a rerun of standard/full mode.
The collocation result has eta 1.0220531880176, two scalar nodes and
max |b^2 H| below 2e-11; shooting gives 1.0220531880189.

## Branch figure

The branch plot has three panels: the n=3 epsilon example above all five
eta-versus-nu curves on common axes, drawn from the 225 reference samples.
The rendered figure was visually checked; the log and source checksum are
recorded in `validation/review/`.
