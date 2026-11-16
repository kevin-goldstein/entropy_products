"""Reproduce integer-index entropy products and both four-node legs at rho=5.

Conventions: alpha=(s,-rho*s), Q^2=(rho,1), phi0=0, d=2,
nu(nu+1)=rho*s^2/2. All quantities below are dimensionless.
The nonlinear matching equation is solved at the metric turning point;
full-interval integration is used as a separate check of both horizons.
Dependencies: numpy, scipy, matplotlib (for plot_integer_return.py).
"""
from pathlib import Path
import argparse
import csv
import json
import math
import platform
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp
try:
    from .output_paths import fresh_path
except ImportError:
    from output_paths import fresh_path

HERE = Path(__file__).resolve().parent


def integrate(nu, rho, epsilon, rtol=1e-13, start=-25., full=False):
    if not (all(math.isfinite(x) for x in (nu,rho,epsilon,rtol,start))
            and nu>0 and rho>0 and 0<rtol<1 and start<0):
        raise ValueError('Require finite inputs, positive nu,rho, 0<rtol<1 and start<0')
    slopes=np.array([1.,-rho])*math.sqrt(2*nu*(nu+1)/rho)
    log_terms=np.log([rho,1.])+slopes*epsilon
    log_v=float(logsumexp(log_terms))
    weights=np.exp(log_terms-log_v)
    vprime_over_v=float(slopes@weights)
    q=math.exp(2*start)
    y0=[start-q/4,1-q/2,epsilon-vprime_over_v*q/8,
        -vprime_over_v*q/4,vprime_over_v**2*q*q/64]
    def rhs(u,y):
        walls=np.exp(2*y[0]+slopes*(y[2]-epsilon)+np.log(weights))
        return [y[1],-sum(walls),y[3],-.5*float(slopes@walls),y[3]**2]
    def maximum(u,y): return y[1]
    maximum.terminal=True
    maximum.direction=-1
    half=solve_ivp(rhs,(start,max(100.,8*max(abs(slopes))*abs(epsilon))),y0,
                   method='DOP853',rtol=rtol,atol=rtol/100,max_step=1.,events=maximum)
    if not half.success or len(half.t_events[0])!=1:
        raise RuntimeError('Metric maximum was not reached')
    tc=float(half.t[-1])
    sol=half
    if full:
        # Do not stop on a small potential between separated reflections.
        # The reflected outer cutoff guarantees reaching the inner tail.
        sol=solve_ivp(rhs,(start,2*tc-start),y0,method='DOP853',
                      rtol=rtol,atol=rtol/100,max_step=1.)
        if not sol.success:raise RuntimeError(sol.message)
    intercept=float(sol.y[0,-1]+sol.t[-1]) if full else 2*tc
    eta=math.exp(2*(math.log(4)+log_v-math.log(rho+1)-intercept))
    walls=np.exp(2*sol.y[0]+slopes[:,None]*(sol.y[2]-epsilon)+np.log(weights)[:,None])
    energy=sol.y[1]**2+sol.y[3]**2+walls.sum(axis=0)
    nodes=int(np.count_nonzero(sol.y[2,:-1]*sol.y[2,1:]<0))
    return dict(nu=float(nu),rho=float(rho),epsilon=float(epsilon),eta=eta,
                scalar_velocity=float(sol.y[3,-1]),
                max_energy_error=float(np.max(np.abs(energy-1))),
                nodes=nodes if full else 2*nodes,
                G=float((2 if full else 4)*sol.y[4,-1]),
                midpoint_time=tc,end_time=float(sol.t[-1]),steps=len(sol.t),
                rtol=rtol,start=start,full_interval=full)


def tune_nu(rho,epsilon,guess,rtol=1e-13):
    f=lambda x:integrate(x,rho,epsilon,rtol)['scalar_velocity']
    for width in [.015,.04,.1,.25,.5]:
        lo,hi=max(.01,guess-width),guess+width
        if f(lo)*f(hi)<0:
            nu=brentq(f,lo,hi,xtol=2e-13,rtol=2e-14)
            row=integrate(nu,rho,epsilon,rtol)
            if row['nodes']!=4:raise RuntimeError('Continuation changed node count')
            return row
    raise RuntimeError('Could not bracket matching root')


def endpoint(rho,side):
    if isinstance(rho,bool) or not math.isfinite(rho) or rho<=0:
        raise ValueError('rho must be finite and positive')
    if isinstance(side,bool) or side not in (-1,1):
        raise ValueError('side must be +1 or -1')
    def angle(s):
        return (5+side)*math.atan(2/s)+(5-side)*math.atan(2/(rho*s))-math.pi
    s=brentq(angle,.01,100.,xtol=1e-14)
    slopes=np.array([s,-rho*s]);kappa=np.hypot(2,slopes)
    normals=np.column_stack((2/kappa,slopes/kappa))
    v=np.array([1.,0.]);logeta=-2*math.log(rho+1)
    for j in range(5):
        a=(j+(side<0))%2;p=float(v@normals[a])
        if p<=0:raise RuntimeError('Nonphysical reflection')
        logeta-=4*p/kappa[a]*math.log(p*p/[rho,1][a])
        v-=2*p*normals[a]
    return dict(nu=(math.sqrt(1+2*rho*s*s)-1)/2,eta=math.exp(logeta),
                s=s,rho=rho,side=side,exit_error=float(max(abs(v-[-1,0]))))


def check_full_interval(row, tolerance=1e-9):
    """Require both horizon regularity and the energy constraint."""
    values=(row['eta'],row['scalar_velocity'],row['max_energy_error'])
    if (not all(math.isfinite(x) for x in values) or row['eta']<=0
            or row['nodes']!=4 or abs(row['scalar_velocity'])>tolerance
            or row['max_energy_error']>tolerance):
        raise RuntimeError(f'Failed full horizon check: {row}')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=HERE/'results')
    args=parser.parse_args(argv)
    try:
        out=fresh_path(args.output_dir)
    except ValueError as exc:
        parser.error(str(exc))
    out.mkdir(parents=True,exist_ok=True)
    cases=[(1.1,.25,.45),(1.2,.65,.95),(5.,-.8,-.5)]
    checks=[]
    for rho,lo,hi in cases:
        for start,rtol in [(-25.,1e-11),(-30.,1e-13),(-32.,3e-14)]:
            root=brentq(lambda e:integrate(4,rho,e,rtol,start)['scalar_velocity'],
                        lo,hi,xtol=2e-14,rtol=1e-14)
            row=integrate(4,rho,root,rtol,start,True)
            check_full_interval(row)
            checks.append(row)
        group=checks[-3:]
        if max(abs(row['eta']-group[-1]['eta']) for row in group)>1e-8:
            raise RuntimeError('Fixed-integer products failed tolerance refinement')
    amplitudes=np.unique(np.r_[np.linspace(.005,.4,55),np.linspace(.4,1.2,45),
                               np.linspace(1.2,3.,28),4.,6.,8.,10.])
    branch=[dict(nu=4.,rho=5.,epsilon=0.,eta=1.,G=0.,nodes=0,
                 scalar_velocity=0.,max_energy_error=0.,midpoint_time=math.log(2),
                 end_time=math.log(2),steps=0,rtol=1e-13,start=-25.,full_interval=False)]
    guess=4.
    for a in amplitudes:
        row=tune_nu(5.,-float(a),guess)
        if row['max_energy_error']>1e-9 or abs(row['scalar_velocity'])>1e-9:
            raise RuntimeError(f'Failed continuation check: {row}')
        branch.append(row);guess=row['nu']
    with (out/'rho5_four_node_branch.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(branch[0]));writer.writeheader();writer.writerows(branch)
    # The epsilon>0 leg of the same four-node mode leaves nu=4 upward.
    positive=[dict(branch[0])];guess=4.
    for a in amplitudes:
        row=tune_nu(5.,float(a),guess)
        if row['max_energy_error']>1e-9 or abs(row['scalar_velocity'])>1e-9:
            raise RuntimeError(f'Failed continuation check: {row}')
        positive.append(row);guess=row['nu']
    if not (np.all(np.diff([r['nu'] for r in positive])>0)
            and np.all(np.diff([r['eta'] for r in positive])>0)):
        raise RuntimeError('The epsilon>0 leg is expected to be monotone in nu and eta')
    with (out/'rho5_four_node_branch_positive.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(positive[0]));writer.writeheader();writer.writerows(positive)
    index=int(np.argmin([r['nu'] for r in branch]));guess=branch[index]['nu']
    left,right=sorted([branch[index-2]['epsilon'],branch[index+2]['epsilon']])
    fit=minimize_scalar(lambda e:tune_nu(5.,e,guess,1e-12)['nu'],bounds=(left,right),
                        method='bounded',options={'xatol':1e-9})
    if not fit.success:
        raise RuntimeError('Fold minimization failed: '+str(fit.message))
    fold=tune_nu(5.,fit.x,fit.fun)
    large=branch[-1];large_full=integrate(large['nu'],5.,large['epsilon'],full=True)
    end=endpoint(5.,-1)
    check_full_interval(large_full)
    if abs(large_full['eta']-end['eta'])>1e-7:
        raise RuntimeError('Large-amplitude product disagrees with the reflection endpoint prediction')
    plarge=positive[-1];plarge_full=integrate(plarge['nu'],5.,plarge['epsilon'],full=True)
    pend=endpoint(5.,1)
    check_full_interval(plarge_full)
    if abs(plarge_full['eta']-pend['eta'])>1e-7:
        raise RuntimeError('Large-amplitude epsilon>0 product disagrees with the reflection endpoint prediction')
    report={'settings':{'method':'DOP853','matching':'phi_dot=0 at U maximum',
                        'charge_squares':[5,1],'nu_return':4,'node_count':4},
            'fixed_integer_checks':checks,'fold':fold,'endpoint':end,
            'large_amplitude_check':large_full,
            'endpoint_eta_difference':large_full['eta']-end['eta'],
            'samples':len(branch),'maximum_branch_constraint_error':max(r['max_energy_error'] for r in branch),
            'maximum_branch_matching_residual':max(abs(r['scalar_velocity']) for r in branch),
            'positive_endpoint':pend,'positive_large_amplitude_check':plarge_full,
            'positive_endpoint_eta_difference':plarge_full['eta']-pend['eta'],
            'positive_samples':len(positive),
            'positive_maximum_branch_constraint_error':max(r['max_energy_error'] for r in positive),
            'positive_maximum_branch_matching_residual':max(abs(r['scalar_velocity']) for r in positive),
            'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__}
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'returns':checks[2::3],'fold':fold,'endpoint':end,'samples':len(branch),
                     'endpoint_eta_difference':report['endpoint_eta_difference']},indent=2))
    return 0

if __name__=='__main__':raise SystemExit(main())
