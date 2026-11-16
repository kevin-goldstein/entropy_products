#!/usr/bin/env python3
"""Reproduce the interior matching, exterior checks and validation figure.
Run from anywhere with Python + numpy, scipy, mpmath and matplotlib installed.
Use --plot-only to redraw the figure from the supplied numerical samples.
"""
from pathlib import Path
import argparse,json,subprocess,sys
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--plot-only',action='store_true');a=p.parse_args()
def run(*args):subprocess.run([sys.executable,*map(str,args)],check=True)
if not a.plot_only:
 run(ROOT/'interior/refine_interior.py')
 run(ROOT/'interior/crosscheck_dop853.py')
 d=json.loads((ROOT/'interior/deficit_matching.json').read_text());e=json.loads((ROOT/'interior/excess_matching.json').read_text())
 pars=[dict(branch='deficit',phi_plus='0.2',nu=d['parameter'],eta=d['convergence'][-1]['eta'],charges_squared=['1','1']),dict(branch='excess',phi_plus=e['parameter'],alpha1='sqrt7',alpha2='-2sqrt7',eta=e['convergence'][-1]['eta'],charges_squared=['2','1'])]
 (ROOT/'numerics/branch_parameters.json').write_text(json.dumps(pars,indent=2)+'\n')
 run(ROOT/'numerics/verify_exterior_scaling.py')
run(ROOT/'plotting/plot_endpoint_scaling.py','--samples',ROOT/'numerics/endpoint_scaling_samples.csv','--summary',ROOT/'numerics/endpoint_scaling_summary.json','--output',ROOT.parent/'figures/endpoint_scaling.pdf')
