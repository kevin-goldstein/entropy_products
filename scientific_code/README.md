# Scientific code

Core numerical and symbolic calculations for *Entropy Products and the
Extremal Limit That Never Comes*. The code computes two-horizon black-hole solutions, entropy-product
deficits and excesses, fixed-coupling branches, exterior orbits and supporting
exact controls. Installation, citation and license are described in the
repository [README](../README.md).

## Installation

The reference environment is Python **3.14.3** with the exact package versions
in `requirements.txt`. No Sage installation is required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.
Use that interpreter for the `python3` commands below. Other Python versions and
platforms have not been validated. Run without `-O` or `PYTHONOPTIMIZE`:
assertions are part of the scientific checks.

## Run the calculations

```sh
python3 run.py                         # central results (quick mode)
python3 run.py --mode standard         # additional exact and regression checks
python3 run.py --mode full --list      # inspect every available task
python3 run.py --only quartic          # one exact calculation
python3 -m unittest discover -s tests -v  # runner and output-routing tests
```

Fresh data go to `results/data/`, and logs, timings, environment details and
pass/fail summaries go to `results/validation/`. These directories are ignored
by Git. The supplied `data/generated/` and `validation/reference/` records are
kept separate from fresh runs. The runner works from any working directory.

To regenerate the branch, deficit, orbit and family plots and the epsilon
summary from the supplied data:

```sh
python3 run.py --only plot_branches plot_deficit plot_orbit plot_families numerical_regime plot_excess
```

Plots appear in `results/data/figures/`. Input readers prefer freshly generated
data in the selected output directory and otherwise use the supplied reference
data. The orbit plot recomputes its plotting trajectory. See the
[calculation map](docs/CALCULATIONS.md) for the underlying calculations.

Quick mode covers the central numerical and exact calculations. Standard mode
adds the remaining controls. Full mode adds the continuation tasks and the exact
higher-mode table, which can take hours. Use
`--list` to see the selection and `--timeout SECONDS` for an optional per-task
limit. Any failing task makes the runner return a nonzero exit status.

## Guide

| Path | Contents |
| --- | --- |
| `run.py` | Task selection, output routing and execution records |
| `calculations/` | Entropy expansion, branch shooting, exterior orbit and figures |
| `scripts/` | Collocation, two-sided shooting, covariant charges, continuation and exact controls |
| `controls/` | Coupling-law, Toda, translation, virial and Hessian checks |
| `tests/` | Runner tests |
| `data/generated/` | Reference data and figures |
| `validation/reference/` | Task logs and environment records |
| `docs/` | Reproduction instructions, paper-to-code maps and validation coverage |
| `manifest.py`, `MANIFEST.sha256` | Checksums of the files in this directory |

- [Detailed reproduction instructions](docs/REPRODUCING.md)
- [Calculations, outputs and scope](docs/CALCULATIONS.md)
- [Validation coverage and measured timings](docs/VALIDATION.md)

The deficit windows concern the symmetric exponential-coupling model.
Unequal-coupling controls establish a regular excess example and explore both
signs of epsilon over stated finite ranges. Their endpoints and refinement
spreads are numerical evidence, not certified global bounds. The calculation
map distinguishes independent methods from regression guards.

To verify the files, run `python3 manifest.py`. After intentionally changing
files, regenerate the checksums with `python3 manifest.py --write`. Normal runs
under `results/` do not change the reference data.

## Unequal-coupling excess example

```sh
python3 run.py --only asymmetric_excess asymmetric_collocation asymmetric_branch_check plot_excess
```

`asymmetric_excess` solves the fixed theory with couplings `(sqrt(7),-2*sqrt(7))`
and squared charges `(2,1)`, using autonomous and two-sided radial shooting.
It also integrates the coupling identity as a consistency check and constructs
an asymptotically flat exterior. `asymmetric_collocation` uses an analytic
RN-plus-Legendre seed and a separate collocation formulation. They give
`eta = 1.02205318802`. `asymmetric_branch_check` samples additional ratios and
includes the exact B2 control. `plot_excess` generates its profile, the traces
for both signs of epsilon and the figure, with fresh scientific solves.

These tasks are in the standard and full modes. The maximum eta at fixed
couplings is not established. The ~21% excess is a sample on a varying-coupling
curve. The positive fixed-epsilon orbit gap bound is not asserted uniformly over
families in which epsilon changes.
