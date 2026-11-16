"""Independent double-precision full-interior integration of matched branches."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from refine_interior import setup, horizon, mp

OUT=Path(__file__).resolve().parent
results=[]
for case in ['deficit','excess']:
    doc=json.loads((OUT/(case+'_matching.json')).read_text())
    parameter=mp.mpf(doc['parameter'])
    aa,cc,epsilon,V0=setup(case,parameter)
    slopes=list(map(float,aa)); charges=list(map(float,cc))
    initial=list(map(float,horizon(aa,cc,epsilon,mp.mpf(-12))))
    def rhs(t,y):
        U,phi,P,Q=y
        ee=[charge*math.exp(2*U+a*phi) for a,charge in zip(slopes,charges)]
        return P,Q,-sum(ee),-.5*sum(a*e for a,e in zip(slopes,ee))
    def crossing(t,y):return y[1]
    for tol in [1e-10,1e-12,2.3e-14]:
        sol=solve_ivp(rhs,(-12.,20.),initial,method='DOP853',rtol=tol,atol=tol/10,
                      dense_output=True,events=crossing)
        samples=sol.sol(np.linspace(-12,20,1601))
        U,phi,P,Q=samples
        energy=P*P+Q*Q+sum(charge*np.exp(2*U+a*phi) for a,charge in zip(slopes,charges))
        Uf,phif,Pf,Qf=sol.y[:,-1]
        eta=16*math.exp(-2*(Uf+20.))/float(V0)**2
        result={'case':case,'method':'DOP853 full interior, independent of reflection in evolution',
                'rtol':tol,'atol':tol/10,'success':sol.success,'steps':len(sol.t),
                'node_count':len(sol.t_events[0]),'inner_phi':phif,
                'inner_phi_dot':Qf,'inner_U_dot_plus_one':Pf+1,
                'max_energy_residual':float(np.max(abs(energy-1))),
                'eta_from_full_outgoing_metric_asymptote':eta,
                'eta_minus_high_precision_reflection':eta-float(doc['convergence'][-1]['eta'])}
        results.append(result)
        print(json.dumps(result),flush=True)
(OUT/'dop853_crosscheck.json').write_text(json.dumps(results,indent=2)+'\n')
