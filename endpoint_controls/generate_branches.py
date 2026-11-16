"""Reproduce Figure 1's asymmetric branches by solving the smooth radial equations.

Run `python generate_branches.py all --output-dir PATH` from any directory. Raw input tables give
epsilon values and root seeds; their eta values never enter the integration or plot.
The even branches use exact time reflection, then full-interval checks.
The three-node unequal-coupling branch uses full-interval matching directly.
"""
import argparse
import csv
import json
import math
import hashlib
import importlib.metadata
import os
import platform
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp
if __package__:
    from .endpoints import endpoint, symmetric_endpoint, two_node_closed
else:
    from endpoints import endpoint, symmetric_endpoint, two_node_closed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUTPUT = ROOT / 'results' / 'endpoint_controls'
RTOL = 1e-13
START = -25.
TAIL = 1e-24


def integrate(nu, rho, epsilon, rtol=RTOL, full=False):
    if not all(math.isfinite(x) for x in (nu, rho, epsilon, rtol)):
        raise ValueError('Integration parameters must be finite')
    if nu <= 0 or rho <= 0 or not 0 < rtol < 1:
        raise ValueError('Require nu>0, rho>0 and 0<rtol<1')
    s = math.sqrt(2*nu*(nu+1)/rho)
    slopes = np.array([s,-rho*s])
    logv = logsumexp(np.log([rho,1.])+slopes*epsilon)
    weights = np.log([rho,1.])+slopes*epsilon-logv
    ratio = slopes @ np.exp(weights)
    q = math.exp(2*START)
    initial = [START-q/4,1-q/2,epsilon-ratio*q/8,-ratio*q/4]
    def rhs(t,y):
        terms = np.exp(2*y[0]+slopes*(y[2]-epsilon)+weights)
        return [y[1],-sum(terms),y[3],-.5*(slopes @ terms)]
    def event(t,y):
        if full:
            return sum(np.exp(2*y[0]+slopes*(y[2]-epsilon)+weights))-TAIL
        return y[1]
    event.terminal = True
    event.direction = -1
    sol = solve_ivp(rhs,[START,max(400.,4*max(abs(slopes))*abs(epsilon))],
                   initial,method='DOP853',rtol=rtol,atol=rtol/100,events=event)
    if not sol.success or not len(sol.t_events[0]):
        raise RuntimeError(f'Integration incomplete: {sol.message}')
    t = sol.t[-1]
    w,wd,phi,phid = sol.y[:,-1]
    intercept = w+t if full else 2*t
    eta = math.exp(2*(math.log(4)+logv-math.log(rho+1)-intercept))
    terms = np.exp(2*sol.y[0]+slopes[:,None]*(sol.y[2]-epsilon)+weights[:,None])
    energy = sol.y[1]**2+sol.y[3]**2+np.sum(terms,axis=0)
    nodes = int(sum(sol.y[2,:-1]*sol.y[2,1:] < 0))
    return {'epsilon':float(epsilon),'nu':float(nu),'eta':float(eta),
            'rho':float(rho),'residual':float(phid),'energy_error':float(max(abs(energy-1))),
            'nodes':nodes if full else 2*nodes,'end_time':float(t),
            'steps':len(sol.t),'rtol':rtol,'full_interval':bool(full)}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked_solution(row, n, matching_tolerance=1e-9):
    require(row['nodes'] == n, f'Wrong scalar node count: {row}')
    require(math.isfinite(row['eta']) and row['eta'] > 0,
            f'Nonpositive or nonfinite product: {row}')
    require(row['energy_error'] < 1e-9, f'Energy constraint failed: {row}')
    require(abs(row['residual']) < matching_tolerance,
            f'Horizon matching failed: {row}')
    return row


def tune(rho,n,epsilon,guess,rtol=RTOL):
    full = bool(n % 2)
    def residual(nu):
        return integrate(nu,rho,epsilon,rtol,full)['residual']
    nu = brentq(residual,guess-.015,guess+.015,xtol=2e-13,rtol=2e-14)
    result = integrate(nu,rho,epsilon,rtol,full)
    return checked_solution(result, n)


def write_csv(output_dir,name,rows):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir/name).open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def branches(output_dir=DEFAULT_OUTPUT):
    output_dir = Path(output_dir)
    generated = {}
    for rho,n,name in [(2,2,'branch_s_-2s_n2.csv'),(2,3,'branch_s_-2s_n3.csv'),
                       (3,4,'branch_s_-3s_n4.csv')]:
        with (HERE/'inputs'/name).open() as handle:
            seeds = [(float(row['phi_plus_minus_phi0']),float(row['nu']))
                     for row in csv.DictReader(handle)]
        if rho == 3:
            # Resolve the finite-amplitude fold and make the plotted arc smooth.
            x,y = np.array(sorted(seeds)).T
            extra = np.unique(np.r_[np.linspace(-1.2,-.1,45),
                                    np.linspace(-.5,-.3,21)])
            seeds += [(float(e),float(np.interp(e,x,y))) for e in extra]
        unique = sorted(dict(seeds).items())
        rows = [tune(rho,n,e,g) for e,g in unique]
        write_csv(output_dir,name,rows)
        generated[name] = rows
        print(name,len(rows),'max energy error',max(r['energy_error'] for r in rows),flush=True)
    return generated


def validate(output_dir=DEFAULT_OUTPUT):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checks = {'settings':{'method':'DOP853','rtol':RTOL,'atol':RTOL/100,
                          'start':START,'full_tail_potential':TAIL,
                          'root_xtol':2e-13,'root_rtol':2e-14},
              'fixed_theory':[],'endpoints':[],'symmetric':[], 'closed_forms':[]}
    for rtol in (1e-11,RTOL):
        for lo,hi in [(-.2,-.1),(-1.,-.8)]:
            e = brentq(lambda e:integrate(3.85,3,e,rtol)['residual'],lo,hi,xtol=1e-13)
            row=integrate(3.85,3,e,rtol,full=True)
            checked_solution(row, 4)
            require(row['eta'] < 1 if hi == -.1 else row['eta'] > 1,
                    f'Expected deficit/excess distinction failed: {row}')
            checks['fixed_theory'].append(row)
    for rho,n,side in [(2,2,-1),(2,2,1),(2,3,-1),(2,3,1),(3,4,-1),(3,4,1)]:
        end=endpoint(rho,n,side)
        row=tune(rho,n,8*side,end['nu'])
        full=integrate(row['nu'],rho,8*side,full=True)
        row.update({'endpoint_nu':end['nu'],'endpoint_eta':end['eta'],
                    'delta_nu':row['nu']-end['nu'],'delta_eta':row['eta']-end['eta'],
                    'full_interval_residual':full['residual'],
                    'full_interval_eta_difference':full['eta']-row['eta']})
        checked_solution(full, n)
        require(abs(row['delta_eta']) < 1e-8, f'Endpoint limit failed: {row}')
        require(abs(full['eta']-row['eta']) < 1e-8,
                f'Full-interval product differs from reflection solve: {row}')
        checks['endpoints'].append(row)
    for n in range(3,8):
        nu,eta=symmetric_endpoint(n)
        # Full-interval matching is valid for symmetric odd and even modes.
        f=lambda v:integrate(v,1,6.,full=True)['residual']
        v=brentq(f,nu-.001,nu+.001,xtol=2e-13,rtol=2e-14)
        row=integrate(v,1,6.,full=True)
        row.update({'n':n,'endpoint_nu':nu,'endpoint_eta':eta,
                    'delta_nu':v-nu,'delta_eta':row['eta']-eta})
        checked_solution(row, n)
        require(abs(row['delta_eta']) < 1e-8, f'Symmetric limit failed: {row}')
        checks['symmetric'].append(row)
    for rho in [1,1.5,2,3,10,1000]:
        for side in [-1,1]:
            end=endpoint(rho,2,side)
            s,eta=two_node_closed(rho,side)
            require(abs(end['eta']-eta) < 1e-10 and abs(end['s']-s) < 1e-10,
                    f'Closed-form endpoint check failed: rho={rho}, side={side}')
            checks['closed_forms'].append({'rho':rho,'side':side,'eta':eta})
    fit=minimize_scalar(lambda e:tune(3,4,e,3.774,rtol=1e-12)['nu'],
                        bounds=(-.5,-.3),method='bounded',options={'xatol':1e-8})
    require(fit.success, f'Fold minimization failed: {fit.message}')
    checks['fold']=tune(3,4,fit.x,fit.fun)
    for left, right in zip(checks['fixed_theory'][:2], checks['fixed_theory'][2:]):
        require(abs(left['eta']-right['eta']) < 1e-8,
                'Fixed-coupling product did not converge under tolerance refinement')
    (output_dir/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Validation passed; fold:',checks['fold'],flush=True)
    return checks


def environment():
    return {'python':platform.python_version(), 'implementation':platform.python_implementation(),
            'platform':platform.platform(),
            'packages':{name:importlib.metadata.version(name)
                        for name in ('numpy','scipy','matplotlib')}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['branches','validate','all'])
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT,
                        help='fresh data and validation directory; reference data are never overwritten')
    args=parser.parse_args(argv)
    if sys.flags.optimize or os.environ.get('PYTHONOPTIMIZE'):
        parser.error('Run without -O/PYTHONOPTIMIZE so all scientific checks remain active.')
    out=args.output_dir.resolve()
    protected=HERE.resolve()
    if out == protected or protected in out.parents:
        parser.error('Choose a fresh output directory outside the endpoint_controls source/data tree.')
    out.mkdir(parents=True,exist_ok=True)
    generated=branches(out) if args.task in ('branches','all') else {}
    checks=validate(out) if args.task in ('validate','all') else None
    report={'task':args.task, 'environment':environment(),
            'branch_samples':{name:len(rows) for name,rows in generated.items()},
            'asymmetric_samples':sum(len(rows) for rows in generated.values()),
            'validation_executed':checks is not None,
            'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted((HERE/'inputs').glob('*.csv'))}}
    if generated:
        report['maximum_energy_error']=max(r['energy_error'] for rows in generated.values() for r in rows)
        report['maximum_matching_residual']=max(abs(r['residual']) for rows in generated.values() for r in rows)
    if checks:
        report['maximum_endpoint_eta_difference']=max(abs(r['delta_eta']) for r in checks['endpoints'])
        report['maximum_symmetric_eta_difference']=max(abs(r['delta_eta']) for r in checks['symmetric'])
        report['fixed_theory']=checks['fixed_theory'][-2:]
        report['fold']=checks['fold']
    serialized=json.dumps(report,indent=2)+'\n'
    (out/'summary.json').write_text(serialized)
    # Separate task records survive a branches-then-validate runner sequence.
    if args.task != 'all':
        name='branches_summary.json' if args.task == 'branches' else 'validation_summary.json'
        (out/name).write_text(serialized)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
