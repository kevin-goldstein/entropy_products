Numerical continuation of one fixed-eta family to both cold ends
================================================================
From the repository root, with NumPy, SciPy, mpmath, and Matplotlib:
  python run_updates.py full --output-dir results/updates-full
To redraw from supplied samples without rerunning ODEs:
  python run_updates.py quick --output-dir results/updates-quick

The runner copies the reference tree, then runs endpoint validation, this cold
family, and the GM audit. The low-level cold_family/reproduce.py remains usable
inside the copied endpoint_validation/ tree. Direct execution in the distributed
tree overwrites the supplied numerical reference files.

Family: symmetric charges squared (1,1), horizon scalars (+0.2,-0.2),
nu=2.99634741419585323265568512579, eta=0.999859966474219461219717844573.
These seed parameters come from the independently matched interior in the
preceding endpoint_validation/interior calculation. Charges, coupling, and horizon
scalar are fixed. The boundary scalar phi_infinity changes along the orbit.

Numerics: direct DOP853 exterior integration in the monotone scalar, joined
to a twelfth-order regular horizon series. Sixty-digit series arithmetic
retains the tiny distance to the horizon at the large-area end. No exterior
interpolant is extrapolated. Exact local conditions locate the temperature
maximum and mass minimum. Both members at eight target temperatures are
found independently by root solving, including T=1e-6.

Files: full_orbit_samples.csv contains 681 rows; equal_temperature_members.csv
contains 16 rows; cold_family_report.json gives all parameters, settings,
fits, extrema, convergence comparisons, and limitations. The numerical
script is standalone; the plotter takes its sample CSV as a command argument.

Checks: changing step/tolerance and changing horizon offset/series order
changes tested observables by less than 3.3e-12 relative. The scaled
asymptotic Hamiltonian residual is below 2.7e-14 over the sweep. These are
empirical checks, not rigorous interval bounds or certification of all
digits printed in the raw data.

Interpretation and precision:
- Sminus=C/Splus follows the exact map. The eta error in this sweep is an
  arithmetic check; inner-horizon regularity is checked independently in
  endpoint_validation/numerics.
- Curvature columns use exact horizon identities on numerical orbit data;
  they are not independent metric-derivative curvature integrations.
- At the coldest finite-area samples, ordinary double precision resolves D
  but not D-D*. For the tiny excess gap use the endpoint_validation/numerics
  direct quadrature; do not subtract the tabulated entropies and endpoint.
- The scalar contribution to infaller Ricci assumes radial unit timelike
  infall with E=1 relative to normalized infinity. Its divergence does not
  imply intrinsic horizon singularity of the differently normalized,
  non-asymptotically-flat critical geometry.
- The two same-temperature solutions have different boundary moduli.
  They are not two phases in a fixed-modulus thermodynamic ensemble.
