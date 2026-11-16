"""Independent stdlib-only DOPRI5 validation in unscaled U, d=2.
The two roots are read from the refined local reference records.
"""
import math,json
from pathlib import Path
import argparse
try:
 from .output_paths import fresh_path
except ImportError:
 from output_paths import fresh_path
A=[[],[1/5],[3/40,9/40],[44/45,-56/15,32/9],[19372/6561,-25360/2187,64448/6561,-212/729],[9017/3168,-355/33,46732/5247,49/176,-5103/18656],[35/384,0,500/1113,125/192,-2187/6784,11/84]]
B=A[-1]+[0]
D=[B[i]-x for i,x in enumerate([5179/57600,0,7571/16695,393/640,-92097/339200,187/2100,1/40])]
def run(nu,rho,e,tol=2e-13,max_steps=200000):
 if not (all(math.isfinite(x) for x in (nu,rho,e,tol)) and nu>0 and rho>0 and 0<tol<1):
  raise ValueError('Require finite inputs, positive nu,rho and 0<tol<1')
 if isinstance(max_steps,bool) or not isinstance(max_steps,int) or max_steps<1:
  raise ValueError('max_steps must be a positive integer')
 s=math.sqrt(2*nu*(nu+1)/rho); alpha=(s,-rho*s); logq=(math.log(rho),0)
 lv=max(logq[i]+alpha[i]*e for i in range(2)); lv+=math.log(sum(math.exp(logq[i]+alpha[i]*e-lv) for i in range(2)))
 t=-25-lv/2; y=[t,1,e,0,0]; h=.02; count=0; nodes=0; maxerr=0; attempts=0; reached_tail=False
 def rhs(y):
  terms=[math.exp(2*y[0]+alpha[i]*y[2]+logq[i]) for i in range(2)]
  return [y[1],-sum(terms),y[3],-.5*sum(alpha[i]*terms[i] for i in range(2)),y[3]**2]
 while count<max_steps and attempts<10*max_steps:
  attempts+=1
  ks=[]
  for row in A:
   z=[y[i]+h*sum(row[j]*ks[j][i] for j in range(len(row))) for i in range(5)]
   ks.append(rhs(z))
  yn=[y[i]+h*sum(B[j]*ks[j][i] for j in range(7)) for i in range(5)]
  err=max(abs(h*sum(D[j]*ks[j][i] for j in range(7)))/(tol*(1+max(abs(y[i]),abs(yn[i])))) for i in range(5))
  if err<=1:
   nodes+=y[2]*yn[2]<0; y=yn; t+=h; count+=1
   pot=sum(math.exp(2*y[0]+alpha[i]*y[2]+logq[i]) for i in range(2))
   maxerr=max(maxerr,abs(y[1]**2+y[3]**2+pot-1))
   if y[1]<-.9 and pot<1e-26:
    reached_tail=True
    break
  h*=min(3,max(.2,.9*max(err,1e-20)**(-.2)))
  h=min(h,.25)
  if not math.isfinite(err) or t+h==t:
   raise RuntimeError('Unscaled integration encountered an invalid or vanishing step')
 if not reached_tail:
  raise RuntimeError('Unscaled integration did not reach the inner tail within the step limit')
 eta=16*math.exp(-2*(y[0]+t))/(rho+1)**2
 K=(2*nu+1)*y[4]/(nu*(nu+1))
 return {'nu':nu,'rho':rho,'epsilon':e,'eta':eta,'inner_velocity':y[3],'nodes':nodes,'max_energy_error':maxerr,'K_sign_identity':K,'steps':count}
def check_result(row,root):
 values=(row['eta'],row['inner_velocity'],row['max_energy_error'],root['eta'])
 if (not all(math.isfinite(x) for x in values) or row['eta']<=0
     or row['nodes']!=4 or abs(row['inner_velocity'])>1e-10
     or row['max_energy_error']>1e-9 or abs(row['eta']-root['eta'])>1e-9):
  raise RuntimeError('Independent full-interval validation failed')

def main(argv=None):
 here=Path(__file__).resolve().parent
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--data-dir',type=Path,default=here/'reference_data')
 parser.add_argument('--output',type=Path,default=here/'results/independent_unscaled_checks.json')
 args=parser.parse_args(argv)
 source=args.data_dir.resolve()/'validation.json'
 try:
  output=fresh_path(args.output,inputs=[source])
 except ValueError as exc:
  parser.error(str(exc))
 if not source.is_file():
  parser.error('Missing input: '+str(source))
 data=json.loads(source.read_text())
 roots=[next(r for r in reversed(data['fixed_integer_checks']) if r['rho']==rho) for rho in (1.1,5.)]
 rows=[run(4,r['rho'],r['epsilon']) for r in roots]
 for row,root in zip(rows,roots):
  check_result(row,root)
 output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps(rows,indent=2)+'\n')
 print('Independent full-interval checks passed; maximum eta difference',max(abs(r['eta']-s['eta']) for r,s in zip(rows,roots)))
 return 0

if __name__=='__main__':raise SystemExit(main())
