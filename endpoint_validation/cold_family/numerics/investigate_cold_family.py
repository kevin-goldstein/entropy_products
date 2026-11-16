#!/usr/bin/env python3
"""Numerical sweep of the fixed-phi+=0.2, eta!=1 symmetric orbit.

Dependencies: Python, NumPy, SciPy, mpmath. Run: python investigate_cold_family.py
The large-area end is evaluated from a regular horizon power series, never by
extrapolating the exterior interpolant. The runaway end uses direct DOP853
integration. Inner data are inherited from the independently matched regular
seed, and the exact orbit map preserves their entropy product.
"""
from pathlib import Path
import csv,json,math,sys,time
import numpy as np
import scipy
from scipy.integrate import solve_ivp,quad
from scipy.optimize import brentq
import mpmath as mp
mp.mp.dps=60
HERE=Path(__file__).resolve().parent
NU=mp.mpf('2.99634741419585323265568512579')
PH=mp.mpf('.2')
ETA=mp.mpf('.999859966474219461219717844573')
ALPHA=mp.sqrt(2*NU*(NU+1));BSEED=mp.sqrt(2*mp.cosh(ALPHA*PH));VPLUS=BSEED**2;VPPLUS=2*ALPHA*mp.sinh(ALPHA*PH)

def mul(a,b,n):return [sum(a[k]*b[j-k] for k in range(j+1) if k<len(a) and j-k<len(b)) for j in range(n+1)]
def exp_poly(a,n):
 out=[mp.exp(a[0])]
 for j in range(1,n+1):out.append(sum(k*a[k]*out[j-k] for k in range(1,j+1))/j)
 return out

def horizon_coefficients(order):
 b=[BSEED,mp.mpf('0')];f=[PH]
 for n in range(order):
  den=mul(b,b,n);num=[mp.mpf('0')]*(n+1)
  for a in (ALPHA,-ALPHA):
   ea=exp_poly([a*v for v in f],n)
   for j in range(n+1):num[j]+=a*ea[j]/2
  HH=[]
  for j in range(n+1):HH.append((num[j]-sum(den[k]*HH[j-k] for k in range(1,j+1)))/den[0])
  f.append((HH[n]-n*(n+1)*f[n])/(2*(n+1)**2))
  fp=[(j+1)*f[j+1] for j in range(n+1)];prod=mul(b,mul(fp,fp,n),n)
  b.append(-prod[n]/((n+2)*(n+1)))
 return b,f

def polyval(c,y):return mp.polyval(list(reversed(c)),y)

class Orbit:
 def __init__(self,rtol=3e-14,maxstep=.025,start='0.0001',order=12):
  self.config=dict(rtol=rtol,atol=1e-15,maxstep=maxstep,start=start,order=order,scalar_cutoff=50)
  self.bcoef,self.fcoef=horizon_coefficients(order)
  self.bpcoef=[(j+1)*self.bcoef[j+1] for j in range(len(self.bcoef)-1)]
  self.fpcoef=[(j+1)*self.fcoef[j+1] for j in range(len(self.fcoef)-1)]
  y=mp.mpf(start);phi,b,bp,pp=self.series(y);R=y*(2+y)
  self.join_dphi=phi-PH
  Y=[1+y,mp.log(b),mp.log(R*pp),bp/(b*pp)]
  a=float(ALPHA)
  def deriv(phi,Y):
   r,L,W,z=Y;R=(r-1)*(r+1);vp=2*a*math.sinh(a*phi);AA=vp*R*math.exp(-2*L-2*W)/2
   return [R*math.exp(-W),z,AA,z*2*r*math.exp(-W)-1-z*z-z*AA]
  self.sol=solve_ivp(deriv,(float(phi),50),[float(v) for v in Y],method='DOP853',rtol=rtol,atol=1e-15,max_step=maxstep,dense_output=True,first_step=float(phi-PH)/10)
  if not self.sol.success:raise RuntimeError(self.sol.message)
  # Direct converged scalar-coordinate quadrature; no analytic tail ansatz.
  segments=np.arange(2,50.0001,.25)
  xtail=2*math.fsum(quad(lambda f:math.exp(-float(self.sol.sol(f)[2])),lo,hi,epsabs=1e-100,epsrel=2e-12)[0] for lo,hi in zip(segments[:-1],segments[1:]))
  rr=float(self.sol.sol(2)[0]);self.lamstar=(1+2/(rr-1))*math.exp(-xtail)
  self.Bstar=math.sqrt(self.lamstar)*float(BSEED)
  self.Spstar=math.pi*self.Bstar**2;self.Smstar=float(ETA)*(2*math.pi)**2/self.Spstar
  self.Dstar=self.Spstar-self.Smstar
 def series(self,y):return polyval(self.fcoef,y),polyval(self.bcoef,y),polyval(self.bpcoef,y),polyval(self.fpcoef,y)
 def raw(self,u):
  dphi=mp.exp(mp.mpf(str(u)))
  if dphi<=self.join_dphi:
   # Solve the analytic regular horizon series for its scalar value.
   target=PH+dphi;y=dphi/self.fcoef[1]
   for _ in range(5):y-=(polyval(self.fcoef,y)-target)/polyval(self.fpcoef,y)
   phi,b,bp,pp=self.series(y);lam=1+2/y;aa=(lam-1)/(2*mp.sqrt(lam));c=aa*b
   M=(lam+1)/(2*mp.sqrt(lam))*b-bp/aa;Sigma=-b*pp/aa
   B=mp.sqrt(lam)*BSEED;Sp=mp.pi*B*B;Sm=ETA*(2*mp.pi)**2/Sp;T=c/(2*Sp)
   return dict(phi=float(phi),M=float(M),Sigma=float(Sigma),c=float(c),B=float(B),Sp=float(Sp),Sm=float(Sm),T=float(T),lam=float(lam),W=float(mp.log(y*(2+y)*pp)),z=float(bp/(b*pp)),r=float(1+y),evaluation='horizon_series')
  phi=float(PH+dphi);r,L,W,z=map(float,self.sol.sol(phi));R=(r-1)*(r+1);lam=1+2/(r-1);b=math.exp(L);pp=math.exp(W)/R;aa=(lam-1)/(2*math.sqrt(lam));c=aa*b;M=(lam+1)/(2*math.sqrt(lam))*b-b*pp*z/aa;Sigma=-b*pp/aa;B=math.sqrt(lam)*float(BSEED);Sp=math.pi*B*B;Sm=float(ETA)*(2*math.pi)**2/Sp;T=c/(2*Sp)
  return dict(phi=phi,M=M,Sigma=Sigma,c=c,B=B,Sp=Sp,Sm=Sm,T=T,lam=lam,W=W,z=z,r=r,evaluation='direct_exterior')
 def row(self,u,end=''):
  v=self.raw(u);B=v['B'];Bm=math.sqrt(v['Sm']/math.pi);V=float(VPLUS);a=float(ALPHA);Vinf=2*math.cosh(a*v['phi']);M=v['M'];Sig=v['Sigma'];c=v['c']
  K=lambda b:12/b**4-24*V/b**6+20*V*V/b**8
  F=2*(float(VPPLUS)/(4*c*B*B))**2
  Scaled=(M*M+Sig*Sig-Vinf-c*c)/(M*M+Sig*Sig+Vinf+c*c)
  return dict(end=end,temperature=v['T'],B_outer=B,B_inner=Bm,Splus=v['Sp'],Sminus=v['Sm'],mass=M,scalar_charge=Sig,phi_infinity=v['phi'],DeltaHat=c,entropy_gap=v['Sp']-v['Sm'],gap_over_Sext=(v['Sp']-v['Sm'])/(2*math.pi),eta=v['Sp']*v['Sm']/(2*math.pi)**2,eta_arithmetic_error=v['Sp']*v['Sm']/(2*math.pi)**2-float(ETA),K_outer=K(B),K_inner=K(Bm),scalar_ricci_E1=F,asymptotic_constraint_scaled=Scaled,M2_over_V=M*M/Vinf,Sigma_over_M=Sig/M,u=u,evaluation=v['evaluation'])
 def extrema(self):
  # Exact local conditions: W=0 for Mmin, and M=2DeltaHat for Tmax.
  uM=brentq(lambda u:self.raw(u)['W'],-3,1,xtol=1e-14)
  uT=brentq(lambda u:self.raw(u)['M']/self.raw(u)['c']-2,-3,1,xtol=1e-14)
  return uT,uM
 def roots_for_T(self,T,uT):
  f=lambda u:math.log(self.raw(u)['T']/T)
  return brentq(f,-28,uT,xtol=1e-14),brentq(f,uT,math.log(45-.2),xtol=1e-14)

def writecsv(name,rows):
 with (HERE/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 t0=time.time();ref=Orbit();uT,uM=ref.extrema();Tmax=ref.row(uT,'temperature_maximum');Mmin=ref.row(uM,'mass_minimum')
 targetTs=[.01,.003,.001,.0003,.0001,.00003,.00001,.000001]
 rows=[]
 for T in targetTs:
  aa,bb=ref.roots_for_T(T,uT)
  for u,end in [(aa,'large_area'),(bb,'runaway')]:
   r=ref.row(u,end);r['target_temperature']=T;rows.append(r)
 left,right=ref.roots_for_T(1e-6,uT)
 usleft=np.unique(np.concatenate((np.linspace(left,uT,260),[uM])))
 sweep=[ref.row(float(u),'large_area') for u in usleft]+[ref.row(float(u),'runaway') for u in np.linspace(uT,right,420)]
 writecsv('equal_temperature_members.csv',rows);writecsv('full_orbit_samples.csv',sweep)
 # Independent step/tolerance, horizon offset, and series-order refinements.
 validations=[]
 for config in [dict(rtol=2e-12,maxstep=.1,start='0.0001',order=12),dict(rtol=3e-14,maxstep=.025,start='0.00001',order=14)]:
  test=Orbit(**config);ut,um=test.extrema();new=[]
  for T in targetTs:
   aa,bb=test.roots_for_T(T,ut)
   for u,end in [(aa,'large_area'),(bb,'runaway')]:new.append(test.row(u,end))
  diffs={k:max(abs(n[k]/r[k]-1) for n,r in zip(new,rows)) for k in ['B_outer','B_inner','mass','scalar_charge','phi_infinity','DeltaHat','K_outer','K_inner','scalar_ricci_E1']}
  validations.append(dict(config=test.config,max_relative_difference=diffs,Tmax_relative=test.row(ut)['temperature']/Tmax['temperature']-1,Mmin_relative=test.row(um)['mass']/Mmin['mass']-1,Dstar_relative=test.Dstar/ref.Dstar-1))
 fits=[]
 for end in ['large_area','runaway']:
  for lower,upper in [(1e-6,1e-4),(1e-6,1e-5)]:
   rr=[v for v in sweep if v['end']==end and lower*(1-1e-12)<=v['temperature']<=upper*(1+1e-12)]
   xx=np.log([v['temperature'] for v in rr]); fit={}
   for key in ['mass','Splus','Sminus','phi_infinity','DeltaHat','K_outer','K_inner','scalar_ricci_E1']:
    yy=np.array([v[key] for v in rr]); yy=np.log(yy) if key!='phi_infinity' else yy
    coef=np.polyfit(xx,yy,1); resid=yy-np.polyval(coef,xx)
    fit[key]=dict(slope=float(coef[0]),intercept=float(coef[1]),max_residual=float(max(abs(resid))))
   fits.append(dict(end=end,temperature_range=[lower,upper],samples=len(rr),fits=fit))
 V=float(VPLUS);K=lambda b:12/b**4-24*V/b**6+20*V*V/b**8
 report=dict(parameters=dict(nu=str(NU),alpha=str(ALPHA),phi_plus=str(PH),phi_minus=str(-PH),eta=str(ETA),charges_squared=[1,1],Sext=2*math.pi,seed_B=float(BSEED)),configuration=ref.config,temperature_maximum=Tmax,mass_minimum=Mmin,runaway_endpoint=dict(lambda_star=ref.lamstar,B_outer=ref.Bstar,B_inner=math.sqrt(ref.Smstar/math.pi),Splus=ref.Spstar,Sminus=ref.Smstar,gap=ref.Dstar,gap_over_Sext=ref.Dstar/(2*math.pi),K_outer=K(ref.Bstar),K_inner=K(math.sqrt(ref.Smstar/math.pi)),predicted_power_temperature=4/(4+float(ALPHA)**2),predicted_power_mass_vs_temperature=-float(ALPHA)**2/4),coverage=dict(min_temperature_both_ends=1e-6,sweep_points=len(sweep),equal_temperature_pairs=len(targetTs),endpoint_members=[ref.row(left,'large_area'),ref.row(right,'runaway')]),validation=validations,cold_end_fits=fits,max_scaled_asymptotic_constraint=max(abs(r['asymptotic_constraint_scaled']) for r in sweep),max_eta_arithmetic_error=max(abs(r['eta_arithmetic_error']) for r in sweep),interpretation_notes=['Inner regularity is inherited from the independently matched regular seed by the exact orbit map.','Sminus=C/S_outer; eta_arithmetic_error checks floating-point arithmetic, not an independent integration of the inner horizon.','Near-horizon series evaluates the large-area end; no extrapolation of the exterior interpolant is used.','The two cold ends vary the asymptotic scalar, so this is not a fixed-modulus thermodynamic ensemble.','K_outer, K_inner, and scalar_ricci_E1 are evaluated from the exact analytic horizon identities using numerical orbit data; they are not independent metric-derivative curvature integrations.','At the coldest runaway samples, Splus, Sminus and D have reached their limiting values to double precision. Subtraction cannot resolve D-Dstar or Splus-Splus_star there; use direct endpoint quadrature from the prior scaling verification when these tiny differences are required.'],runtime=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,mpmath=mp.__version__,seconds=time.time()-t0))
 (HERE/'cold_family_report.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(Tmax=Tmax,Mmin=Mmin,runaway=report['runaway_endpoint'],validation=validations,seconds=time.time()-t0),indent=2))
if __name__=='__main__':main()
