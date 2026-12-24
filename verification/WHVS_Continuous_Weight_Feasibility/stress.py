"""Matched boundary stress tests on the Case 1a geometry."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from model import FOV, features, error_jac, jac_fd

HERE=Path(__file__).resolve().parent
WRONG=np.array([2.610551451314558,.47872463520117176,.774230928937607,
                .2890321243851147,-.9685114673632926,-.37399351401426545])
LOW,HIGH=1/.000104,10000.
def margin(x):
    s,p=features(x)
    return float(np.min(FOV-abs(s.reshape(-1,2)))),float(p[:,2].min())
def field(x,log_ratio):
    e,J=error_jac(x)
    # Divide the normal equation by max(1,rho) to avoid overflow.
    a,b=np.exp(-max(log_ratio,0)),np.exp(min(log_ratio,0))
    if a==0:
        return -np.linalg.lstsq(J,e,rcond=None)[0]
    return -np.linalg.solve(a*np.eye(6)+b*J.T@J,a*x+b*J.T@e)
def schedule(direction,sd,sr,mode):
    def value(x):
        lateral=x[:3]-direction*(direction@x[:3])
        # Ratio uses squared Gaussian weights.
        return (2*np.log(sr/sd) if mode=='common_sum' else 0.)+(lateral@lateral)/sr**2-(margin(x)[0]/sd)**2
    return value
def starts():
    rng=np.random.default_rng(20261115)
    output=[]
    for name,base in [('goal',np.zeros(6)),('trap',WRONG)]:
        for _ in range(8):
            while True:
                direction=rng.normal(size=6)
                direction/=np.linalg.norm(direction)
                grid=np.linspace(0,.65,81)
                depth=[margin(base+t*direction) for t in grid]
                hits=[j for j,(m,z) in enumerate(depth) if m<=.002 or z<=.15]
                if not hits:continue
                j=hits[0]
                if depth[j][0]>.002:continue
                x=base+brentq(lambda t:margin(base+t*direction)[0]-.002,grid[j-1],grid[j])*direction
                if margin(x)[1]>.15:break
            output.append((name,x))
    return output
def simulate(x0,ratio,tend=18,step=.075,resolve_initial=False):
    def event(t,x):return min(*margin(x),np.pi-np.linalg.norm(x[3:]))
    event.terminal=True
    event.direction=-1
    def rhs(t,x):return field(x,ratio(x))
    out=solve_ivp(rhs,(0,tend),x0,events=event,rtol=1e-8,atol=1e-10,max_step=step,dense_output=True)
    times=np.linspace(0,out.t[-1],int(out.t[-1]*100)+2)
    if resolve_initial:
        times=np.unique(np.r_[times,np.linspace(0,min(.2,out.t[-1]),2001)])
    states=out.sol(times).T
    logs=np.array([ratio(x) for x in states])
    distance=np.linalg.norm(states-WRONG,axis=1)
    inside=(logs>=np.log(LOW)-1e-12)&(logs<=np.log(HIGH)+1e-12)
    final=states[-1]
    return dict(outcome='boundary_event' if len(out.t_events[0]) else 'solver_failure' if not out.success else
                'goal' if np.linalg.norm(final)<1e-4 else 'near_reference_trap' if distance[-1]<1e-3 else 'other',
                initial_log_ratio=float(logs[0]),peak_log_ratio=float(logs.max()),final_margins=list(margin(final)),final_chart_margin=float(np.pi-np.linalg.norm(final[3:])),minimum_margin=min(margin(x)[0] for x in states),
                min_distance_to_reference_trap=float(distance.min()),final_distance_to_reference_trap=float(distance[-1]),
                final_goal_error=float(np.linalg.norm(final)),final_speed=float(np.linalg.norm(rhs(0,final))),final_state=final.tolist(),
                seconds_in_branch_weight_range=float(np.trapezoid(inside.astype(float),times)),
                seconds_at_or_above_branch_start=float(np.trapezoid((logs>=np.log(LOW)-1e-12).astype(float),times)),
                end_time=float(times[-1]))
def run():
    jobs=[]
    for index,(family,x) in enumerate(starts()):
        direction=x[:3]/np.linalg.norm(x[:3])
        for sd,sr,mode in product([.025,.10],[.05,.20],['common_sum','unit_peak']):
            jobs.append((index,family,x,dict(sd=sd,sr=sr,mode=mode),schedule(direction,sd,sr,mode)))
        for rho in [25.,10000.]:
            jobs.append((index,family,x,dict(rho=rho),lambda x,rho=rho:np.log(rho)))
    for i,(index,family,x,settings,ratio) in enumerate(jobs):
        yield dict(start=index,family=family,initial=x.tolist(),settings=settings,**simulate(x,ratio))
        if (i+1)%20==0: print(i+1,'/',len(jobs),flush=True)
if __name__=='__main__':
    rows=list(run())
    (HERE/'stress.json').write_text(json.dumps(rows,indent=2))
