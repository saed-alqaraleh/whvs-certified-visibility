"""Outward-rounded interval evaluation of the analytic certificate constants.
This verifies bounds only, NOT existence/uniqueness of the numerical equilibrium.
"""
import json
from math import nextafter, inf
from pathlib import Path
from mpmath import iv
iv.dps=40
D=iv.mpf
Q=[[D(v) for v in row] for row in [['0.66','-0.43','2.49'],['1.66','-0.43','2.49'],['1.28','-0.81','2.49'],['0.97','-1.31','2.18']]]

def evaluate(rs,bs):
 r,b=D(rs),D(bs); ms=[];ks=[];zs=[];margins=[]
 for q in Q:
  qn=iv.sqrt(sum(v*v for v in q)); B0=iv.sqrt(1+qn*qn);z=q[2]-B0*r
  S=iv.sqrt(q[0]*q[0]+q[1]*q[1])+B0*r
  B=iv.sqrt(1+(qn+r)**2);H=qn+r+2
  f1=1/z+S/z**2;f2=2/z**2+2*S/z**3
  ms.append((f1*B)**2);ks.append((f2*B*B+f1*H)**2);zs.append(z)
  for j,f in enumerate(['0.8','0.7']):margins.append(D(f)-(abs(q[j])+B0*r)/z)
 M=iv.sqrt(sum(ms));K=iv.sqrt(sum(ks));C=iv.sqrt(b)/2;eta=C*K*r/2
 return dict(M_upper=nextafter(float(M.b),inf),K_upper=nextafter(float(K.b),inf),eta_upper=nextafter(float(eta.b),inf),depth_lower=min(nextafter(float(v.a),-inf) for v in zs),margin_lower=min(nextafter(float(v.a),-inf) for v in margins),interval_M=str(M),interval_K=str(K),interval_eta=str(eta))
a=evaluate('.03','25');b=evaluate('.001','10000')
assert a['M_upper']<4.4 and a['K_upper']<18.8 and a['eta_upper']<.705 and a['depth_lower']>2.09 and a['margin_lower']>.032
assert b['K_upper']<16.8 and b['eta_upper']<.42 and b['depth_lower']>2.17 and b['margin_lower']>.096
out={'r_0.03_rho_25':a,'r_0.001_rho_10000':b,'interval_decimal_precision':40}
(Path(__file__).resolve().parent/'results'/'interval_bounds.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
