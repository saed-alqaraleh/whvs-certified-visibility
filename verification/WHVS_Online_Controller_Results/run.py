"""Matched sampled simulations of a scalar selector and scalar + QP."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from model import FOV, features, image_jacobian

HERE = Path(__file__).resolve().parent
GOAL = features(np.zeros(6))[0]
GRID = np.r_[0., np.geomspace(.001,25,100), np.geomspace(25,1e4,101)[1:]]

def state(x):
    image, points = features(x)
    return image, points[:,2], np.tile(FOV,len(image)//2)-abs(image)

def simulate(x, dt, use_qp, cap, sd=.025, sr=.05):
    initial = x.copy()
    u = x[:3]/np.linalg.norm(x[:3])
    grid = GRID[GRID<=cap]
    min_margin = float('inf')
    fallbacks = 0
    peak = 0.
    status = 'timeout'
    trace = []
    for step in range(round(18/dt)+1):
        image, depth, margin = state(x)
        min_margin=min(min_margin,float(margin.min()))
        if min_margin<=0 or min(depth)<=0 or np.linalg.norm(x[3:])>=np.pi:
            status='geometry_violation'
            break
        if np.linalg.norm(x)<1e-4:
            status='goal'
            break
        if step == round(18/dt):
            break
        J=image_jacobian(x)
        # Both signed margins for each coordinate, including corner cases.
        limits=np.tile(FOV,len(image)//2)
        h=np.r_[limits-image,limits+image]
        A=np.vstack((-J,J,-x))
        b=np.r_[-5*h,.2*(x@x)]
        lateral=x[:3]-u*(u@x[:3])
        nominal=np.exp(np.clip(2*np.log(sr/sd)+(lateral@lateral)/sr**2-(margin.min()/sd)**2,-700,np.log(cap)))
        ratios=np.r_[grid,nominal]
        velocities=np.linalg.solve(
            np.eye(6)+ratios[:,None,None]*(J.T@J),
            -(x+ratios[:,None]*(J.T@(image-GOAL)))[...,None])[...,0]
        feasible=np.all(velocities@A.T>=b+np.r_[np.full(len(h),1e-9),0.],axis=1)
        if feasible.any():
            candidates=np.flatnonzero(feasible)
            index=candidates[np.argmin(abs(np.log1p(ratios[candidates])-np.log1p(nominal)))]
            v=velocities[index]
            rho=float(ratios[index])
            peak=max(peak,rho)
            qp=False
        elif use_qp:
            reference=velocities[-1]
            res=minimize(lambda v:.5*np.sum((v-reference)**2),reference,
                         jac=lambda v:v-reference,constraints=[LinearConstraint(A,b,np.inf)],
                         method='SLSQP',options={'ftol':1e-12,'maxiter':100})
            if not res.success or np.min(A@res.x-b)<-1e-8:
                status='qp_failed'
                break
            v=res.x
            rho=None
            qp=True
            fallbacks+=1
        else:
            status='scalar_grid_empty'
            break
        trace.append([step*dt,*x,float(margin.min()),rho,qp])
        # Hold pose-coordinate velocity between samples and check 10 substeps.
        for m in range(1,11):
            intermediate=x+(dt*m/10)*v
            _,z,margin_i=state(intermediate)
            min_margin=min(min_margin,float(margin_i.min()))
            if margin_i.min()<=0 or z.min()<=0 or np.linalg.norm(intermediate[3:])>=np.pi:
                status='geometry_violation'
                x=intermediate
                break
        else:
            x=x+dt*v
            continue
        break
    trace.append([step*dt,*x,float(state(x)[2].min()),None,False])
    return dict(outcome=status,initial=initial.tolist(),time=step*dt,
                final_norm=float(np.linalg.norm(x)),min_sampled_margin=min_margin,
                peak_selected_ratio=peak,qp_steps=fallbacks,trace=trace)

def main():
    baseline=json.loads((HERE/'stress.json').read_text())
    starts={r['start']:(r['family'],r['initial']) for r in baseline}
    rows=[]
    for dt in [.02,.01]:
        for cap,fallback in [(25,False),(25,True),(10000,False)]:
            group=[]
            for index,(family,initial) in sorted(starts.items()):
                result=simulate(np.array(initial),dt,fallback,cap)
                group.append(dict(start=index,family=family,dt=dt,cap=cap,fallback=fallback,**result))
            rows.extend(group)
            print(dt,cap,fallback,[(r['start'],r['outcome'],r['qp_steps']) for r in group],flush=True)
    (HERE/'results.json').write_text(json.dumps(rows,separators=(',',':')))

if __name__=='__main__':
    main()
