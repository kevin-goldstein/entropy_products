Integer-index return controls, 4 November 2026

These scripts reproduce the integer-nu examples and the two four-node
legs (epsilon<0 and epsilon>0) at rho=5 shown in the supplement. No numerical values are read from the attached
figure, and no entropy products are supplied as solver inputs.

Conventions:
  alpha_1=s, alpha_2=-rho*s; Q_1^2=rho, Q_2^2=1;
  phi_0=0; nu(nu+1)=rho*s^2/2; d=2.
Thus V'''(0)=rho*s^3*(1-rho^2). The phrase 'charges (rho,1)'
in the proposal must be understood as charge squares.

Python dependencies: numpy, scipy, matplotlib; see the repository requirements.
The supplied reference records were made with Python 3.12.14 / NumPy 2.3.5.
A complete fresh run also passes in the pinned Python 3.14.3 package environment.

Preferred entry point, from the repository root:
  python run.py --mode integers
This writes results/integer_controls/, runs the independent verification on
those fresh records, then writes results/figure_scripts/fold_return.pdf.
Use --output-dir PATH to select another fresh output root.
To plot the supplied records through the current public entry point:
  python figure_scripts/plot_integer_return.py

The standalone scripts remain available. From this directory, run:
  python integer_returns.py
  python independent_unscaled.py --data-dir results
  python plot_integer_return.py --data-dir results

The default outputs are written to results/. The committed reference_data/
contains validated records. To plot the reference record directly:
  python plot_integer_return.py
Standalone outputs default to integer_controls/results/, relative to the
scripts, even when invoked from another working directory. The verification
script accepts --data-dir and --output; the plot accepts the same options;
the generator accepts --output-dir. Supplied source and reference trees are
protected against accidental output overwrites.

integer_returns.py solves the smooth nonlinear equations using DOP853,
matching phi_dot=0 at the metric maximum for four-node time-even solutions.
It then integrates across the full interval directly. The final cutoff
is the reflected outer cutoff, avoiding premature termination at a weak
potential between well separated reflections. It checks node counts,
inner scalar velocity and the Hamiltonian constraint. The stored G is
2 times the full integral of phi_u^2, equivalently 4 times the half integral.
Three tolerance/start-point refinements validate the fixed integer roots.
Checks enforce the node count, energy and inner velocity bounds, refinement
agreement, successful fold minimization and agreement with the analytic
endpoint. A numerical failure makes the command fail instead of emitting a
success record.

independent_unscaled.py uses a separately implemented, standard-library
Dormand-Prince solver in unscaled U, integrating to the inner potential
tail without using midpoint reflection. It checks the two examples used
in the Letter (rho=1.1 and rho=5) against the refined records. The maximum
product difference is below 2e-11.
Failure to reach the inner tail within the step limit, excessive energy error,
or disagreement with the generated root also makes this command fail.

The epsilon<0 rho=5 leg has 131 samples from epsilon=0 to -10.
Its integer return is at epsilon=-0.6289756170824, eta=1.0715322525619.
The epsilon=-10 endpoint check agrees with the separated reflection
prediction to approximately 1e-9 in eta. That predicted endpoint is
(nu,eta)=(4.2799771618590,1.3903206877950).
The epsilon>0 leg of the same four-node mode has 131 samples from
epsilon=0 to 10. It leaves nu=4 upward and is checked to be monotone in
nu and eta, with no fold. Its epsilon=10 endpoint check agrees with the
separated reflection prediction (nu,eta)=(5.9331871782969,1.6231799076017)
to 4e-11 in eta. It was generated with Python
3.13.18, NumPy 2.5.3 and
SciPy 1.18.1; validation.json records this separately.
The open RN marker denotes the epsilon=0 limiting solution; scalar
node count labels the nonconstant branch, not the constant scalar itself.

The figure is a single PDF showing both legs. Arrowheads indicate
increasing |epsilon|. The star marks the return of the epsilon<0 leg
through nu=4, and the diamonds the separated reflection predictions for the
large-|epsilon| limits.
On 4<nu<4.28 the two legs give two excess solutions with different eta;
the curves do not cross over the sampled range.

The local matching construction and the pre-existing projective orbit
map establish regular horizons and asymptotically flat completions.
These controls do not classify every branch, prove a universal ordering
of gradient action between return legs, or establish global endpoint
convergence for arbitrary couplings.
