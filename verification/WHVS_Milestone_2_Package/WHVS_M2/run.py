"""Reproduce the analytic bound checks, equilibrium certificates and adaptive simulations."""
import json
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp
from interval_ad import Q, I, iv, validate_root, validate_parameter_segment
from model import FOV, features, field, error_jac, gradient

OUT = Path(__file__).resolve().parent / 'results'
SEED = np.array([2.610551451314558,.47872463520117176,.774230928937607,
                 .2890321243851147,-.9685114673632926,-.37399351401426545])

def region():
    radius = I('.06')
    depths, planes, curvature = [], [], []
    for point in Q:
        norm = iv.sqrt(sum(component**2 for component in point))
        movement = radius * iv.sqrt(1 + norm**2)
        depth = point[2] - movement
        transverse = iv.sqrt(point[0]**2 + point[1]**2) + movement
        a = norm + radius
        b_squared = 1 + a**2
        d = (a + iv.sqrt(a**2 + 4))/2
        f1 = iv.sqrt(depth**2 + transverse**2)/depth**2
        f2 = (transverse + iv.sqrt(transverse**2 + depth**2))/depth**3
        curvature.append((f2*b_squared + f1*d)**2)
        depths.append(depth)
        for coordinate, limit in enumerate([I('.8'), I('.7')]):
            for sign in [-1, 1]:
                planes.append(limit*point[2]+sign*point[coordinate]
                              -iv.sqrt(1+limit**2)*movement)
    k_bound = iv.sqrt(sum(curvature))
    eta = I('2.5')*k_bound*radius/2
    assert k_bound.b < I('11.36') and eta.b < I('.852')
    assert all(z.a > I('2') for z in depths)
    assert all(m.a > I('.0036') for m in planes)
    return dict(radius=.06,rho_max=25,K=str(k_bound),eta=str(eta),
                depth_bounds=list(map(str,depths)),signed_plane_bounds=list(map(str,planes)))

def continuation():
    center = SEED.copy()
    rows = []
    for ratio in [10000, 8000, 6000, 5000, 4500, 4000]:
        result = root(lambda x: gradient(x,ratio),center,tol=1e-11)
        if np.linalg.norm(result.fun)>1e-10 or np.linalg.norm(result.x)<.1:
            break
        center=result.x
        certificate=validate_root(center,repr(1/ratio),width=1e-9)
        certificate['requested_ratio']=ratio
        rows.append(certificate)
    band=None
    for half in [5e-7,2e-7,1e-7,5e-8,1e-8]:
        candidate=validate_parameter_segment(SEED,'0.0001',half)
        if candidate['valid']:
            band=candidate
            break
    assert rows[0]['valid'] and band is not None
    return dict(point_certificates=rows,continuous_band=band)

def adaptive():
    rng=np.random.default_rng(20261115)
    directions=rng.normal(size=(8,6))
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    starts=[SEED,*list(SEED+.01*directions)]
    trials=[]
    for sd,sr,normalization in product([.025,.10],[.05,.20],['common_sum','unit_peak']):
        for index,start in enumerate(starts):
            unit=start[:3]/np.linalg.norm(start[:3])
            def ratio(x):
                s,_=features(x)
                border=np.min(FOV-np.abs(s.reshape(-1,2)))
                perpendicular=x[:3]-unit*(unit@x[:3])
                path=np.linalg.norm(perpendicular)
                log_ratio=(path/sr)**2-(border/sd)**2
                if normalization=='common_sum':
                    log_ratio+=2*np.log(sr/sd)
                # Numerical overflow guard. Record any activation at sampled states.
                return log_ratio
            def rhs(t,x):
                return field(x,np.exp(np.clip(ratio(x),-700,35)))
            def border_event(t,x):
                s,p=features(x)
                return min(np.min(FOV-np.abs(s.reshape(-1,2))),p[:,2].min())
            border_event.terminal=True
            border_event.direction=-1
            def cap_event(t,x):
                return 35-ratio(x)
            cap_event.terminal=True
            cap_event.direction=-1
            tr=solve_ivp(rhs,(0,15),start,events=[border_event,cap_event],rtol=1e-8,atol=1e-10,max_step=.08)
            assert tr.success
            trials.append(dict(sd=sd,sr=sr,normalization=normalization,start_index=index,
                               outcome='fov_or_depth_event' if len(tr.t_events[0]) else
                                       'ratio_guard_event' if len(tr.t_events[1]) else
                                       'goal' if np.linalg.norm(tr.y[:,-1])<1e-4 else 'other',
                               final_pose_norm=float(np.linalg.norm(tr.y[:,-1])),
                               min_sampled_margin=float(min(border_event(t,x) for t,x in zip(tr.t,tr.y.T))),
                               peak_sampled_log_ratio=float(max(ratio(x) for x in tr.y.T))))
    return trials

if __name__=='__main__':
    for name,run in [('region',region),('continuation',continuation),('adaptive',adaptive)]:
        result=run()
        (OUT/(name+'.json')).write_text(json.dumps(result,indent=2))
        print(name,'complete',flush=True)
