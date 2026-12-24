"""Compare numerically partitioned scalar weights, QP, and matched baselines."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import LinearConstraint, brentq, minimize
from stress import WRONG, margin
from model import FOV, error_jac
from intervals import feasible_intervals, velocity

HERE=Path(__file__).resolve().parent
SETTINGS=[(.025,.05)]
DT=.02
TOL=1e-10

def generate():
    rng=np.random.default_rng(20261116)
    states=[]
    for family,base in [('goal',np.zeros(6)),('trap',WRONG)]:
        for edge in [.0005,.005,.025]:
            for _ in range(4):
                for attempt in range(5000):
                    d=rng.normal(size=6)
                    d/=np.linalg.norm(d)
                    ts=np.linspace(0,.85,41)
                    values=[margin(base+t*d) for t in ts]
                    hits=[i for i,(m,z) in enumerate(values) if m<=edge or z<=.15]
                    if not hits:continue
                    i=hits[0]
                    if values[i][0]>edge or i==0:continue
                    t=brentq(lambda t:margin(base+t*d)[0]-edge,ts[i-1],ts[i])
                    x=base+t*d
                    if margin(x)[1]>.15 and np.linalg.norm(x[3:])<np.pi:break
                else:raise RuntimeError("start generator exhausted")
                states.append(dict(family=family,edge=edge,initial=x.tolist()))
    return states

def inequalities(x,J,e,goal):
    y=e+goal
    limits=np.tile(FOV,len(y)//2)
    h=np.r_[limits-y,limits+y]
    A=np.vstack((-J,J,-x))
    lower=np.r_[-5*h,.2*(x@x)]
    return A,lower

def choose(x,J,e,A,lower,nominal,cap):
    v=velocity(x,J,e,nominal)
    if np.min(A@v-lower)>=-TOL:
        return v,nominal,False
    options=[]
    for lo,hi in feasible_intervals(x,J,e,A,lower,cap):
        preferred=np.clip(nominal,lo,hi)
        options.extend([preferred,(lo+hi)/2,lo,hi])
    for rho in sorted(options,key=lambda z:abs(np.log1p(z)-np.log1p(nominal))):
        v=velocity(x,J,e,rho)
        if np.min(A@v-lower)>=-TOL:
            return v,float(rho),True
    return None,None,True

def run(initial, controller, cap, sd=.025, sr=.05):
    from model import features
    goal=features(np.zeros(6))[0]
    x=np.array(initial)
    u=x[:3]/np.linalg.norm(x[:3])
    smallest=margin(x)[0]
    qp_calls=0
    partitions=0
    peak=0.
    max_search_ratio=0.
    trace=[]
    failure=None
    outcome='timeout'
    for j in range(901):
        if np.linalg.norm(x)<1e-4:
            outcome='goal';break
        if j==900:break
        e,J=error_jac(x)
        A,lower=inequalities(x,J,e,goal)
        lateral=x[:3]-u*(u@x[:3])
        log_nominal=2*np.log(sr/sd)+(lateral@lateral)/sr**2-(margin(x)[0]/sd)**2
        if controller=='adaptive':
            # Same overflow-safe form as the archived stress test.
            from stress import field
            v=field(x,log_nominal)
            rho=float(np.exp(min(log_nominal,700)))
        elif controller=='fixed':
            rho=float(cap);v=velocity(x,J,e,rho)
        else:
            nominal=np.exp(np.clip(log_nominal,-700,np.log(cap)))
            v,rho,partition=choose(x,J,e,A,lower,nominal,cap)
            partitions+=partition
            if v is None:
                if failure is None:failure=dict(time=j*DT,pose=x.tolist())
                if controller=='scalar':
                    outcome='scalar_no_witness';break
                reference=velocity(x,J,e,nominal)
                opt=minimize(lambda w:.5*np.sum((w-reference)**2),reference,
                             jac=lambda w:w-reference,constraints=[LinearConstraint(A,lower,np.inf)],
                             method='SLSQP',options={'ftol':1e-12,'maxiter':100})
                if not opt.success or np.min(A@opt.x-lower)<-1e-8:
                    outcome='qp_failed';break
                v=opt.x;qp_calls+=1
            elif partition:
                max_search_ratio=max(max_search_ratio,rho)
        if rho is not None:peak=max(peak,rho)
        trace.append([j*DT,*x,rho])
        for sub in range(1,11):
            candidate=x+(sub*DT/10)*v
            m,z=margin(candidate)
            smallest=min(smallest,m)
            if m<=0 or z<=0 or np.linalg.norm(candidate[3:])>=np.pi:
                x=candidate
                outcome='geometry_violation'
                break
        else:
            x=candidate
            continue
        break
    return dict(outcome=outcome,minimum_sampled_margin=smallest,final_norm=float(np.linalg.norm(x)),
                final_distance_to_reference_equilibrium=float(np.linalg.norm(x-WRONG)),
                qp_steps=qp_calls,interval_calls=partitions,peak_ratio=peak,
                max_ratio_chosen_by_interval_search=max_search_ratio,first_no_scalar_witness=failure,trace=trace)

def main():
    from model import features
    goal=features(np.zeros(6))[0]
    prev={r['start']:r['initial'] for r in json.loads((HERE/'previous_stress.json').read_text())}
    audit=[]
    for i in [8,9]:
        x=np.array(prev[i]);e,J=error_jac(x);A,lower=inequalities(x,J,e,goal)
        intervals={str(c):feasible_intervals(x,J,e,A,lower,c) for c in [25,50,10000]}
        assert intervals['25']==[] and intervals['50']
        endpoint=intervals['50'][0][0]
        assert np.min(A@velocity(x,J,e,endpoint)-lower)>-1e-8
        audit.append(dict(start=i,intervals=intervals))
    (HERE/'old_starts_audit.json').write_text(json.dumps(audit,indent=2))
    print('audit',audit,flush=True)
    starts=generate()
    (HERE/'starts.json').write_text(json.dumps(starts,indent=2))
    result=[]
    with (HERE/'heldout.jsonl').open('w') as out:
        for controller,cap in [('scalar',25),('scalar',50),('fallback',25),('fixed',25),('fixed',10000),('adaptive',None),('scalar',10000)]:
            group=[]
            for i,start in enumerate(starts):
                row=dict(start=i,controller=controller,cap=cap,**start,**run(start['initial'],controller,cap))
                group.append(row)
                out.write(json.dumps(row,separators=(',',':'))+'\n')
                out.flush()
            print(controller,cap,Counter(r['outcome'] for r in group),sum(r['qp_steps'] for r in group),flush=True)

if __name__=='__main__':
    main()
