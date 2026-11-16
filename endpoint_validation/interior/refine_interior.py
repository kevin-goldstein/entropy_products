"""Independent regular-interior reflection shooting; no exterior asymptotic input.

Delta=1, U=tau+o(1) at the outer horizon, so b_+=2.
Analytic horizon series + arbitrary-precision Taylor time stepping.
"""
import json
import sys
from pathlib import Path
import mpmath as mp

OUT = Path(__file__).resolve().parent
mp.mp.dps = 55


def setup(case, parameter):
    if case == 'deficit':
        alpha = mp.sqrt(2 * parameter * (parameter + 1))
        return (alpha, -alpha), (mp.mpf(1), mp.mpf(1)), mp.mpf('.2'), mp.mpf(2)
    alpha = mp.sqrt(7)
    return (alpha, -2 * alpha), (mp.mpf(2), mp.mpf(1)), parameter, mp.mpf(3)


def horizon(slopes, charges, epsilon, start, order=14):
    # q=exp(2*tau); U=tau+sum u_n q^n, phi=eps+sum v_n q^n.
    u, v = [mp.mpf(0)], [mp.mpf(0)]
    ee = [[charge * mp.exp(a * epsilon)] for a, charge in zip(slopes, charges)]
    for n in range(1, order + 1):
        u.append(-sum(e[n-1] for e in ee) / (4*n*n))
        v.append(-sum(a*e[n-1] for a,e in zip(slopes,ee)) / (8*n*n))
        for a, e in zip(slopes, ee):
            e.append(sum(j*(2*u[j]+a*v[j])*e[n-j] for j in range(1,n+1))/n)
    z = mp.exp(2*start)
    return [start+sum(u[n]*z**n for n in range(1,order+1)),
            epsilon+sum(v[n]*z**n for n in range(1,order+1)),
            1+sum(2*n*u[n]*z**n for n in range(1,order+1)),
            sum(2*n*v[n]*z**n for n in range(1,order+1))]


def taylor(y, slopes, charges, order):
    c = [[w] for w in y]
    ee = [[charge * mp.exp(2*y[0]+a*y[1])] for a,charge in zip(slopes,charges)]
    for n in range(order):
        c[0].append(c[2][n]/(n+1))
        c[1].append(c[3][n]/(n+1))
        c[2].append(-sum(e[n] for e in ee)/(n+1))
        c[3].append(-sum(a*e[n] for a,e in zip(slopes,ee))/(2*(n+1)))
        if n+1 < order:
            for a,e in zip(slopes,ee):
                e.append(sum(e[j]*(2*c[2][n-j]+a*c[3][n-j]) for j in range(n+1))/(n+1))
    return c


def polyval(c, h):
    val=c[-1]
    for a in reversed(c[:-1]):
        val=val*h+a
    return val


def shoot(case, parameter, step=mp.mpf('.06'), order=28, start=mp.mpf(-7), audit=False):
    slopes,charges,epsilon,V0 = setup(case,parameter)
    tau=start
    y=horizon(slopes,charges,epsilon,start)
    energy_max=mp.mpf(0)
    nodes=0
    count=0
    while True:
        c=taylor(y,slopes,charges,order)
        yn=[polyval(ci,step) for ci in c]
        if yn[2] <= 0:
            dt=mp.findroot(lambda h:polyval(c[2],h),(mp.mpf(0),step))
            yn=[polyval(ci,dt) for ci in c]
            tau+=dt
            y=yn
            break
        if y[1]*yn[1]<0:
            nodes+=1
        y=yn
        tau+=step
        count+=1
        if audit:
            energy=y[2]**2+y[3]**2+sum(Q*mp.exp(2*y[0]+a*y[1]) for a,Q in zip(slopes,charges))
            energy_max=max(energy_max,abs(energy-1))
        if count>10000:
            raise RuntimeError('turning point not found')
    residual = y[1] if case=='deficit' else y[3]
    eta=16*mp.exp(-4*tau)/(V0*V0)
    if not audit:
        return residual
    energy=y[2]**2+y[3]**2+sum(Q*mp.exp(2*y[0]+a*y[1]) for a,Q in zip(slopes,charges))
    return {'case':case,'parameter':mp.nstr(parameter,45),
            'alpha':mp.nstr(slopes[0],45),'phi_plus':mp.nstr(epsilon,45),
            'eta':mp.nstr(eta,45),'turn_tau':mp.nstr(tau,45),
            'turn_U':mp.nstr(y[0],45),'turn_phi':mp.nstr(y[1],45),
            'turn_phi_dot':mp.nstr(y[3],45),
            'matching_residual':mp.nstr(residual,8),
            'energy_residual_max':mp.nstr(max(energy_max,abs(energy-1)),8),
            'step':str(step),'order':order,'start':str(start),'steps':count+1,
            'half_interval_nodes':nodes}


def refine(case):
    guess=mp.mpf('2.9963474141956' if case=='deficit' else '.44279366227')
    print('refining',case,flush=True)
    root=mp.findroot(lambda z:shoot(case,z),(guess-mp.mpf('1e-8'),guess+mp.mpf('1e-8')),
                     tol=mp.mpf('1e-33'),maxsteps=12)
    print('root',case,mp.nstr(root,45),flush=True)
    rows=[]
    for step,order,start in [('.06',28,'-7'),('.04',30,'-7'),('.04',30,'-8')]:
        row=shoot(case,root,mp.mpf(step),order,mp.mpf(start),True)
        rows.append(row)
        print(json.dumps(row),flush=True)
    result={'method':'55-digit Taylor integration, analytic horizon series, regular reflection at U_dot=0',
            'parameter':str(root),'convergence':rows}
    (OUT/(case+'_matching.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    for case in sys.argv[1:] or ['deficit','excess']:
        refine(case)
