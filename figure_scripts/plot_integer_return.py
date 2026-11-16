#!/usr/bin/env python3
"""Plot the supplement's integer-return figure (both four-node legs) from supplied or fresh data."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integer_controls.plot_integer_return import main

if __name__ == '__main__':
    # Match the other figure entry points' fresh-output convention.
    arguments = sys.argv[1:]
    if not any(arg == '--output' or arg.startswith('--output=') for arg in arguments):
        arguments += ['--output', str(ROOT / 'results/figure_scripts/fold_return.pdf')]
    raise SystemExit(main(arguments))
