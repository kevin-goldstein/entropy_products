#!/usr/bin/env python3
"""Recompute the full cold orbit and its supplement figure, or redraw data."""
from pathlib import Path
import argparse,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--plot-only',action='store_true');args=p.parse_args()
here=Path(__file__).resolve().parent;root=here.parents[1]
if not args.plot_only:
 subprocess.run([sys.executable,str(here/'numerics/investigate_cold_family.py')],check=True)
subprocess.run([sys.executable,str(here/'plotting/plot_cold_family.py'),'--samples',str(here/'numerics/full_orbit_samples.csv'),'--output',str(root/'figures/cold_family.pdf')],check=True)
