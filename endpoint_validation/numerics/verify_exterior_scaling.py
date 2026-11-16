#!/usr/bin/env python3
"""Direct numerical exterior endpoint quadrature, with no scaling ansatz in x.

Run with Python, NumPy, SciPy, and mpmath installed:
 python verify_exterior_scaling.py
Dependency versions are written to endpoint_scaling_summary.json.

We solve in phi with r_+=1,r_-=-1, B^2=V(phi_+), b'_+=0.
Y=(r,L=log b,W=log(R phi'),z=dlogb/dphi).
The exact endpoint distance is x=2 int_phi^infty exp(-W) dphi.
We approximate infinity by increasing numerical cutoffs; no predicted p,q
or asymptotic tail formula enters the endpoint location or gap computation.
"""
from pathlib import Path
import csv,json,math,time,sys
import scipy
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp,quad

HERE=Path(__file__).resolve().parent
mp.mp.dps=60
PARAM_FILE=HERE/'branch_parameters.json'


def make_model(par):
 ph=mp.mpf(par['phi_plus'])
 if 'nu' in par:
  nu=mp.mpf(par['nu']);a=mp.sqrt(2*nu*(nu+1));slopes=[a,-a]
 else:
  exact={'sqrt7':mp.sqrt(7),'-2sqrt7':-2*mp.sqrt(7)}
  slopes=[exact[par['alpha1']],exact[par['alpha2']]]
 charges=[mp.mpf(q) for q in par['charges_squared']]
 def pot(x,der=0):return sum(q*a**der*mp.exp(a*x) for q,a in zip(charges,slopes))
 return ph,slopes,charges,pot

def series_mul(a,b,n):return [sum(a[k]*b[j-k] for k in range(j+1) if k<len(a) and j-k<len(b)) for j in range(n+1)]
def exp_poly(a,n):
 out=[mp.exp(a[0])]
 for j in range(1,n+1):out.append(sum(k*a[k]*out[j-k] for k in range(1,j+1))/j)
 return out

def horizon_data(par,eps,order=12):
 ph,slopes,charges,pot=make_model(par)
 B=mp.sqrt(pot(ph));b=[B,mp.mpf('0')];f=[ph]
 for n in range(order):
  # Coefficient H_n of V'(phi)/(2b^2), known before finding phi_(n+1).
  den=series_mul(b,b,n)
  numerator=[mp.mpf('0')]*(n+1)
  for q,a in zip(charges,slopes):
   expa=exp_poly([a*v for v in f],n)
   for j in range(n+1):numerator[j]+=q*a*expa[j]/2
  H=[]
  for j in range(n+1):H.append((numerator[j]-sum(den[k]*H[j-k] for k in range(1,j+1)))/den[0])
  f.append((H[n]-n*(n+1)*f[n])/(2*(n+1)**2))
  fp=[(j+1)*f[j+1] for j in range(n+1)]
  prod=series_mul(b,series_mul(fp,fp,n),n)
  b.append(-prod[n]/((n+2)*(n+1)))
 eps=mp.mpf(str(eps))
 ev=lambda coef:sum(v*eps**j for j,v in enumerate(coef))
 bp=ev([(j+1)*b[j+1] for j in range(len(b)-1)])
 pp=ev([(j+1)*f[j+1] for j in range(len(f)-1)])
 bb=ev(b);phi=ev(f);r=1+eps;R=r*r-1;w=R*pp
 Y=[r,mp.log(bb),mp.log(w),bp/(bb*pp)]
 return float(phi),np.array([float(y) for y in Y]),float(B),[float(a) for a in slopes],[float(q) for q in charges]

def solve_case(par,config):
 phi0,Y0,B,slopes,charges=horizon_data(par,config['horizon_offset'],config.get('series_order',12))
 a1,a2=slopes;q1,q2=charges
 def potential(phi):return q1*math.exp(a1*phi)+q2*math.exp(a2*phi)
 def deriv(phi,Y):
  r,L,W,z=Y;R=(r-1)*(r+1)
  vp=q1*a1*math.exp(a1*phi)+q2*a2*math.exp(a2*phi)
  A=vp*R*math.exp(-2*L-2*W)/2
  return [R*math.exp(-W),z,A,z*2*r*math.exp(-W)-1-z*z-z*A]
 started=time.time()
 sol=solve_ivp(deriv,(phi0,config['cutoff']),Y0,method='DOP853',rtol=config['rtol'],atol=config['atol'],max_step=config['max_step'],dense_output=True,first_step=(phi0-float(par['phi_plus']))/10)
 if not sol.success:raise RuntimeError(sol.message)
 samples=np.arange(.5,18.0001,.025)
 extra=np.arange(18.25,config['cutoff']+.0001,.25)
 nodes=np.concatenate((samples,extra))
 if nodes[-1]<config['cutoff']:nodes=np.append(nodes,config['cutoff'])
 def integrand(phi):return math.exp(-float(sol.sol(phi)[2]))
 # Independent local quadratures and reverse accumulation avoid cancellation.
 integrals=[];quaderr=0.
 for low,high in zip(nodes[:-1],nodes[1:]):
  val,err=quad(integrand,float(low),float(high),epsabs=1e-100,epsrel=config.get('quad_rtol',2e-12),limit=80)
  integrals.append(val);quaderr+=err
 tail=np.zeros(len(nodes));acc=0.
 for i in range(len(nodes)-2,-1,-1):
  acc=math.fsum((acc,integrals[i]));tail[i]=2*acc
 ref=int(np.argmin(abs(nodes-2.)))
 r_ref=float(sol.sol(nodes[ref])[0]);lam_ref=1+2/(r_ref-1)
 lamstar=lam_ref*math.exp(-tail[ref])
 rstar=1+2/(lamstar-1)
 Vzero=sum(charges);Sext=math.pi*Vzero;eta=float(par['eta']);Spseed=math.pi*B*B;Smseed=eta*Sext*Sext/Spseed
 Spstar=lamstar*Spseed;Smstar=Smseed/lamstar;Hstar=Spstar+Smstar;Dstar=Spstar-Smstar
 p=4/(4+a1*a1);qlog=2*a1/(4+a1*a1)
 rows=[];constraints=[];lams=[]
 for i,phi in enumerate(samples):
  r,L,W,z=map(float,sol.sol(phi));R=(r-1)*(r+1);lam=1+2/(r-1)
  bb=math.exp(L);phiprime=math.exp(W)/R;aa=(lam-1)/(2*math.sqrt(lam));c=aa*bb
  M=(lam+1)/(2*math.sqrt(lam))*bb-bb*phiprime*z/aa;Sigma=-bb*phiprime/aa
  Splus=lam*Spseed;T=c/(2*Splus);V=potential(phi);x=float(tail[i]);gap=Spstar*math.expm1(x)-Smstar*math.expm1(-x)
  terms=[1,-2*r*z*math.exp(W)/R,(z*z+1)*math.exp(2*W)/R,-V*math.exp(-2*L)]
  constraint=abs(math.fsum(terms))/max(map(abs,terms));constraints.append(constraint)
  lams.append(lam*math.exp(-x))
  rows.append(dict(branch=par['branch'],phi_infinity=float(phi),x=x,gap_excess=gap,gap_over_Sext=gap/Sext,temperature=T,mass=M,scalar_charge=Sigma,DeltaHat=c,Splus=Splus,M2_over_V=M*M/V,Sigma_over_M=Sigma/M,Delta2_over_V=c*c/V,M_T_power=M*T**(a1*a1/4),Mgap_over_T=M*gap/T,Mgap_over_T_expected=4*p*Spstar*Hstar,Mgap_over_T_relative=M*gap/T/(4*p*Spstar*Hstar),constraint_relative=constraint))
 fits=[]
 for lower,upper in [(1e-8,1e-4),(1e-10,1e-6),(1e-12,1e-8)]:
  rr=[v for v in rows if lower<=v['gap_over_Sext']<=upper]
  xx=np.log([v['gap_over_Sext'] for v in rr]);fit={}
  for key in ['temperature','mass','phi_infinity']:
   yy=np.array([v[key] for v in rr]);yy=np.log(yy) if key!='phi_infinity' else yy
   co=np.polyfit(xx,yy,1);res=yy-np.polyval(co,xx)
   fit[key]=dict(slope=float(co[0]),intercept=float(co[1]),max_residual=float(max(abs(res))))
  fits.append(dict(gap_range=[lower,upper],points=len(rr),fits=fit))
 report=dict(branch=par['branch'],parameters=par,configuration=config,alpha_dominant=a1,predicted_p=p,predicted_q=qlog,lambda_star=lamstar,r_star=rstar,Splus_star=Spstar,Sminus_star=Smstar,Dstar_over_Sext=Dstar/Sext,quadrature_error_estimate=2*quaderr,max_relative_constraint=max(constraints),lambda_star_ref_disagreement=max(abs(v/lamstar-1) for v in lams),fit_windows=fits,solver_evaluations=sol.nfev,seconds=time.time()-started,at_smallest_gap=rows[-1])
 report['numerically_integrated_cutoff_increments']={}
 for lo,hi in [(20.,30.),(30.,40.),(40.,50.)]:
  if hi<=config['cutoff']:
   report['numerically_integrated_cutoff_increments'][f'{lo:g}_to_{hi:g}']=2*math.fsum(v for v,low,high in zip(integrals,nodes[:-1],nodes[1:]) if low>=lo and high<=hi)
 report['runtime_versions']={'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'mpmath':mp.__version__}
 return rows,report

def main():
 pars=json.loads(PARAM_FILE.read_text())
 configs=[
 dict(name='reference',rtol=3e-14,atol=1e-15,max_step=.025,horizon_offset=1e-4,cutoff=50.),
 dict(name='accuracy',rtol=2e-12,atol=2e-14,max_step=.15,horizon_offset=1e-4,cutoff=50.),
 dict(name='step',rtol=3e-14,atol=1e-15,max_step=.05,horizon_offset=1e-4,cutoff=50.),
 dict(name='offset',rtol=3e-14,atol=1e-15,max_step=.025,horizon_offset=1e-5,cutoff=50.),
 dict(name='cutoff30',rtol=3e-14,atol=1e-15,max_step=.025,horizon_offset=1e-4,cutoff=30.),
 dict(name='cutoff40',rtol=3e-14,atol=1e-15,max_step=.025,horizon_offset=1e-4,cutoff=40.)]
 reports=[];allrows=[]
 for par in pars:
  base=None
  for cfg in configs:
   rows,report=solve_case(par,cfg)
   if cfg['name']=='reference':base=rows;allrows+=rows
   else:
    focus=[(a,b) for a,b in zip(base,rows) if 1e-12<=a['gap_over_Sext']<=1e-4]
    report['comparison_to_reference']={key:max(abs(b[key]/a[key]-1) for a,b in focus) for key in ['x','gap_excess','temperature','mass','M2_over_V','Sigma_over_M']}
   reports.append(report)
   print(par['branch'],cfg['name'],'D*/Sext',report['Dstar_over_Sext'],'constraint',report['max_relative_constraint'],'seconds',round(report['seconds'],2),flush=True)
 with (HERE/'endpoint_scaling_samples.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 (HERE/'endpoint_scaling_summary.json').write_text(json.dumps(reports,indent=2)+'\n')
 print('Wrote',len(allrows),'samples and',len(reports),'convergence reports.',flush=True)
if __name__=='__main__':main()
