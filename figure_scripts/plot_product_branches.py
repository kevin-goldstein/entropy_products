#!/usr/bin/env python3
"""Reproduce the current three-panel Letter Figure 1 from checked branch data.

Default inputs are supplied reference data. Use --data-dir to plot a fresh
endpoint_controls run. Outputs go to results/figure_scripts/ by default.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results' / 'figure_scripts' / 'product_branches.pdf')
    parser.add_argument('--data-dir', type=Path,
                        default=ROOT / 'endpoint_controls' / 'reference_data')
    parser.add_argument('--symmetric-source', type=Path,
                        default=ROOT / 'figure_scripts' / 'figure_data' / 'branch_trace.csv')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from endpoint_controls.plot_figure import main as plot
    plot(args.output.resolve(), data_dir=args.data_dir.resolve(),
         symmetric_source=args.symmetric_source.resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
