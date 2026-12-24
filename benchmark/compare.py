"""Matched ideal-model comparison against a generic CLF-CBF QP baseline."""
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from model import POINTS, FOV, field, features, image_jacobian
ROOT=Path(__file__).resolve().parent
DT=.02

def qp(x,points,buffer=0.):
    y,_=features(x,points)
    j=image_jacobian(x,points)
    h=np.tile(FOV,len(y)//2)-buffer
    velocity=-x
    C=np.vstack((np.column_stack((-j,np.zeros(len(y)))),np.column_stack((j,np.zeros(len(y)))),np.r_[-x,1.],np.r_[np.zeros(6),1.]))
    lim=np.r_[-5*(h-y),-5*(h+y),.2*(x@x),0.]
    if np.min(C@np.r_[velocity,0.]-lim)>=0:
        return velocity
    ref=np.r_[velocity,0.]
    scale=np.r_[np.ones(6),100.]
    q=minimize(lambda u:.5*np.sum(scale*(u-ref)**2),ref,
               jac=lambda u:scale*(u-ref),constraints=[LinearConstraint(C,lim,np.inf)],
               method='SLSQP', options={'maxiter':100,'ftol':1e-11})
    return q.x[:6] if q.success and np.min(C@q.x-lim)>-1e-8 else None

def run(start,points,weights,method):
    x=np.array(start,dtype=float)
    duration=[]; trace=[]; smallest=float('inf')
    out='timeout'
    for k in range(900):
        if np.linalg.norm(x)<1e-4:
            out='goal';break
        t=perf_counter_ns()
        v=qp(x,points,0.001 if method=='qp_buffer' else 0.) if method.startswith('qp') else field(x,weights[min(k,len(weights)-1)],points)
        duration.append((perf_counter_ns()-t)/1e3)
        if v is None:
            out='solver_failure';break
        m0=float('inf')
        for i in range(11):
            z=x+DT*(i/10)*v
            y,p=features(z,points)
            margin=float(np.min(FOV-abs(y.reshape(-1,2))))
            smallest=min(smallest,margin)
            m0=min(m0,margin)
            if margin<=0 or p[:,2].min()<=0 or np.linalg.norm(z[3:])>=np.pi:
                out='geometry_violation';break
        trace.append([k*DT,*map(float,x),m0])
        if out=='geometry_violation':break
        x=z
    return dict(outcome=out,updates=len(duration),min_sampled_margin=smallest,final_norm=float(np.linalg.norm(x)),command_us=duration,trace=trace)

def main():
    rows=[]
    for p in sorted(ROOT.glob('certificate_*.json'))+sorted(ROOT.glob('planar/*.json')):
        d=json.loads(p.read_text())
        if 'route' in d:
            c=d['route'];points=POINTS;weights=[50.]*c['initial_ratio_50_updates']+[0.]*c['updates_at_ratio_zero']+[25.]
        else:
            c=d;points=np.array(d['geometry'],dtype=float)
            weights=[(float(l)+float(h))/2 for l,h in d['schedule']]+[0.]*d['radial_updates']+[25.]
        for method in ['scheduled','qp','qp_buffer']:
            row=dict(case='case1' if 'route' in d else 'planar',fixture=p.relative_to(ROOT).as_posix(),
                     method=method,**run(c['start'],points,weights,method))
            print(row['fixture'],method,row['outcome'],row['updates'],flush=True)
            rows.append(row)
    (ROOT/'results.json').write_text(json.dumps(rows,separators=(',',':')))

if __name__=='__main__':main()
