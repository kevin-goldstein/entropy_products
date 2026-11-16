# Calculations and outputs

This page maps each calculation to its implementation and output. Output paths
are relative to the selected data directory (`results/data/` for fresh runs;
`data/generated/` for supplied data). Log names are relative to the selected
log directory (`results/validation/MODE/` for fresh runs; reference records are
under `validation/reference/`). General existence, integrability and global
statements are analytic arguments, not numerical outputs.

## Calculations

| Calculation | Implementation | Output or validation record |
| --- | --- | --- |
| Surface-charge conventions and radial conservation | `scripts/cps.py`, `static_K.py`, `check_K_conservation.py`, `check_K_dyonic4d.py` | corresponding logs; symbolic identities and explicit residuals |
| Reduced field equations | `scripts/reduced_equations_check.py` | corresponding logs |
| Second- and third-order scalar projections, including the degree-seven cancellation | `scripts/c3_exact.py` | `c3_exact.log`; rational projections |
| Coupling derivative of the entropy product and low-order deficit coefficients | `controls/coupling_series_control.py` | `coupling_series_control.log`; electric/magnetic/axionic terms, RN normalization and independent low-order projections |
| Exact B2 Toda equations, constraint and endpoint identity | `controls/toda_b2_control.py` | `controls/toda_b2_control.json`; with independent IVP refinement |
| Collocation and two-sided shooting of tuned branches, with convergence refinements | `scripts/bvp_collocation.py`, `tuned_branch_bvp.py`, `test_tuned_branch_bvp.py` | `bvp/tuned_branch_bvp.json`, `bvp/independent_double_shoot.json`, `bvp/profiles/*.json` |
| Reversible half-interval shooting at small epsilon | `calculations/half_interval_scan.py` | `branch/amplitude_scan.csv`, `branch/half_interval_validation.json` |
| Fixed-coupling matching, the five symmetric branches and scalar node counts | `calculations/reversible_branches.py`, `branch_trace.py`; `controls/fixed_coupling_control.py` | `branches/branch_trace.csv`, `.json`, `branches/fixed_coupling_scan.csv`, `branches/fixed_coupling_control.json`; 45 epsilon values per branch through 6, fixed-theory solves, endpoint refinements and A2 controls |
| Exact quartic signs for modes 1 to 20 | `calculations/higher_modes.py` | `higher_modes/higher_modes_results.tsv`, `higher_modes/provenance.json` |
| Quartic deficit coefficient | `calculations/quartic.py`; numerical comparison in `half_interval_scan.py` | `branch/quartic_exact.json`, `branch/amplitude_scan.csv` |
| Reference-value regression guards | `calculations/validate_core.py` | `branch/core_validation.json`; expected-number guards, not independent derivations |
| Orbit action, target map, collar asymptotics and fixed-charge identities; singular-endpoint fluxes | `controls/general_translation_check.py` | `controls/general_translation.json` |
| Exterior orbit: physical data, critical radius, limiting gap, mass minimum, temperature maximum and endpoint exponents | `calculations/orbit_scan.py` | `orbit/orbit_data.csv`, `orbit/orbit_metadata.json`, `orbit/orbit_convergence.json` |
| Near-horizon continuation map, balancing, fluxes and flat family | `scripts/klr_continuation.py`, `continued_bvp.py` | corresponding logs; `continuation/continued_bvp.json` |
| Entropy Hessian and second variation | `controls/second_variation_control.py` | `controls/second_variation.json`; exact Legendre Hessian, collocation profiles, refinements and charge-preserving finite differences |
| Static virial identities and averages | `controls/check_static_virial.py` | `check_static_virial.log`, `controls/check_static_virial.log` |
| Exact A1+A1 Toda family | `scripts/toda_exact.py` | `toda_exact.log` |

## Plots and summaries

| Plot or summary | Data task | Plot task | Output |
| --- | --- | --- | --- |
| Symmetric branches: one epsilon example and the five eta-versus-nu curves | `branch_trace` | `plot_branches` | `branches/branch_trace.csv`, `figures/branches.pdf` |
| Small-epsilon deficit | `half_interval_scan` | `plot_deficit` | `branch/amplitude_scan.csv`, `figures/deficit.pdf` |
| Unequal-coupling scalar profile and entropy product | `asymmetric_excess` and even-branch continuation | `plot_excess` | `asymmetric/profile_interior.csv`, `profile_exterior.csv`, `branch_r2_n2.csv`, `figures/excess_example.pdf` |
| Exterior mass and temperature | `orbit_scan` | `plot_orbit` | `orbit/orbit_data.csv`, `figures/orbit.pdf` |
| Family-domain schematic | `orbit_scan`, `half_interval_scan` results | `plot_families` (no physical solve) | `figures/families.pdf`, `figures/families_metadata.json` |
| Sampled couplings, deficits, area hierarchy and gap bounds | `branch_trace` | `numerical_regime` | `branches/numerical_regime.csv`, `.json` |

```sh
# plots and summary from the supplied data
python3 run.py --only plot_branches plot_deficit plot_orbit plot_families numerical_regime plot_excess
# regenerate the underlying data first
python3 run.py --only branch_trace fixed_coupling_control half_interval_scan orbit_scan tuned_branch_bvp test_tuned_branch_bvp
```

The orbit plot recomputes its samples from the exterior trajectory, and
`plot_excess` solves its profile and branch afresh; the other plot tasks read
data. With a custom `--output-dir`, plot tasks prefer fresh inputs there and
record any fallback to the supplied data. `--paper-figures-dir DIR` copies the
generated PDFs to `DIR`. Plot metadata files record input checksums.

## Independent methods

The large-epsilon branch samples (epsilon = 6) come from scaled autonomous
integration with cutoff and tolerance refinements, not from radial collocation;
large horizon potential ratios produce very narrow radial layers that the
autonomous variables avoid. The independent overlap is:

- full-interval collocation, two-sided radial shooting and radial half-interval
  reflection shooting at epsilon = 0.2;
- radial half-interval shooting versus scaled autonomous shooting at epsilon =
  0.05, 0.1, ..., 0.35, with coupling differences below 1.6e-12 and product
  differences below 4.6e-13;
- a fixed-nu=2.99 radial half-interval solve checked against reflected
  inner-horizon integration (`branches/fixed_nu_2p99_radial_check.json`).

No independent radial method is claimed for the large-epsilon samples.

## Unequal couplings

- `asymmetric_excess` solves the fixed theory with couplings
  `(sqrt(7),-2*sqrt(7))` by autonomous even matching and two-sided radial
  shooting (orders 6, 8, 10), and constructs the asymptotically flat exterior.
  The coupling integral is a consistency check.
- `asymmetric_collocation` independently reproduces eta within 2e-12 from
  analytic RN-plus-P2 seed data (`data/generated/asymmetric/independent_collocation.json`).
- `asymmetric_branch_check` samples deficits and excesses at several coupling
  ratios, including B2. It does not prove a global boundary or uniqueness.
- Near an integer index n, the local branch at fixed unequal coupling ratio obeys
  eta - 1 = 2 (nu - n)^3 / (3 kappa_n^2) + O((nu - n)^4).

Task logs are in `validation/excess/`.

## Scope

The finite-epsilon branches have empirical convergence evidence; local analytic
existence is proved separately. The five symmetric branches concern the
reflection-symmetric model only. Their lowest sampled couplings are not
certified window edges, and sampled deficits are not certified maxima. A
finite scan without a detected sign change does not exclude tangent roots,
closely spaced pairs, larger epsilon or nonreversible solutions. Each accepted
point has its scalar node count checked independently of the branch label.
Exact-coefficient checks against known constants are regression guards. An
endpoint identity at asymmetric Toda couplings does not imply scalar sign
reflection of the full field equations.
