"""Run from any directory: python run_milestone.py. Seeded, CPU-only."""
from pathlib import Path
import json,platform,csv
import numpy as np
import scipy
from scipy.optimize import least_squares, root
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import *
from certificate import bounds
OUT=Path(__file__).resolve().parent/'results'; OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(20261115)

# Independent differential identities: finite differences and camera-twist model.
checks=[]
for _ in range(16):
 x=rng.normal(size=6)*.04
 checks.append(dict(image_jac_fd=float(np.max(abs(image_jacobian(x)-jac_fd(lambda z:features(z)[0],x,1e-6)))),
                    twist_identity=float(np.max(abs(image_jacobian(x)@pose_velocity_map(x)-interaction_matrix(x))))))
assert max(c['image_jac_fd'] for c in checks)<1e-8
assert max(c['twist_identity'] for c in checks)<1e-10

# A documented seed makes this a reproduction, not an exhaustive root search.
seed=np.array([2.65625449,.4671788,.87172442,.30456435,-1.00464895,-.3826482])
ibvs=root(lambda x:error_jac(x)[1].T@error_jac(x)[0],seed,tol=1e-11)
assert np.linalg.norm(ibvs.fun)<1e-10
rho=10000.
sol=root(lambda x:gradient(x,rho),ibvs.x,tol=1e-11)
xeq=sol.x
assert np.linalg.norm(sol.fun)<1e-10
H=jac_fd(lambda x:gradient(x,rho),xeq)
H=(H+H.T)/2
F=jac_fd(lambda x:field(x,rho),xeq)
e,J=error_jac(xeq); s,p=features(xeq)
eq=dict(rho=rho,x=xeq.tolist(),camera_position_norm_m=float(np.linalg.norm(xeq[:3])),
        rotation_norm_rad=float(np.linalg.norm(xeq[3:])),rotation_norm_deg=float(np.degrees(np.linalg.norm(xeq[3:]))),
        image_residual_norm=float(np.linalg.norm(e)),gradient_residual_norm=float(np.linalg.norm(sol.fun)),
        velocity_norm=float(np.linalg.norm(field(xeq,rho))),image_features=s.reshape(-1,2).tolist(),
        min_depth=float(p[:,2].min()),min_fov_margin=float(np.min(FOV-abs(s.reshape(-1,2)))),
        hessian_eigenvalues=np.linalg.eigvalsh(H).tolist(),jacobian_eigenvalues_real=np.linalg.eigvals(F).real.tolist(),
        image_jacobian_singular_values=np.linalg.svd(J,compute_uv=False).tolist(),
        twist_interaction_singular_values=np.linalg.svd(interaction_matrix(xeq),compute_uv=False).tolist())
# Check eigenvalue evidence against a second finite-difference scale.
F2=jac_fd(lambda x:field(x,rho),xeq,2e-6)
eq['linearization_max_entry_disagreement']=float(np.max(abs(F-F2)))
assert np.linalg.eigvalsh(H).min()>1e-3
assert np.linalg.eigvals(F).real.max()<-.7
assert np.max(abs(F-F2))<1e-5
print('Equilibrium verified numerically',eq,flush=True)

# Nearby trajectories: no clipping, no safety filter, no reset of the rotation chart.
times=np.linspace(0,20,401)
near=[]; near_curves=[]; alltr=[]
for i in range(24):
 d=rng.normal(size=6); d=.01*d/np.linalg.norm(d)
 x0=xeq+d
 tr=solve_ivp(lambda t,x:field(x,rho),(0,20),x0,t_eval=times,rtol=1e-9,atol=1e-11,max_step=.1)
 assert tr.success
 margins=[np.min(FOV-abs(features(x)[0].reshape(-1,2))) for x in tr.y.T]
 depths=[features(x)[1][:,2].min() for x in tr.y.T]
 dist=np.linalg.norm(tr.y.T-xeq,axis=1)
 near.append(dict(trial=i,initial=x0.tolist(),final_distance_to_wrong_equilibrium=float(dist[-1]),
                  final_norm_to_goal=float(np.linalg.norm(tr.y[:,-1])),sampled_min_margin=float(min(margins)),
                  sampled_min_depth=float(min(depths))))
 near_curves.append(dist);alltr.append(tr.y.T)
assert max(a['final_distance_to_wrong_equilibrium'] for a in near)<1e-7
assert min(a['sampled_min_margin'] for a in near)>0

# Analytically bounded invariant ball. Time-varying ratio need not be slow.
r=.03; rhomax=25.; cert=bounds(r,rhomax)
cert['rounded_certificate']={'M_upper':4.4,'K_upper':18.8,'C_upper':2.5,'eta_upper':.705,'norm_decay_rate_lower':.295,'depth_lower':2.09,'fov_margin_lower':.032}
assert cert['valid'] and cert['K']<18.8 and cert['M']<4.4 and cert['z_min']>2.09 and cert['fov_margin']>.032
ct=np.linspace(0,12,241); safe=[]; safe_curves=[]; safetr=[]
for i in range(48):
 d=rng.normal(size=6); d=r*d/np.linalg.norm(d)
 mode=i%3
 def schedule(t,x):
  if mode==0:return 25.
  if mode==1:return 12.5*(1+np.sin(30*t))
  # A smooth state-dependent ratio, sharply changing with one pose coordinate.
  return 12.5*(1+np.tanh(200*x[0]))
 tr=solve_ivp(lambda t,x:field(x,schedule(t,x)),(0,12),d,t_eval=ct,rtol=1e-8,atol=1e-10,max_step=.04)
 assert tr.success
 norms=np.linalg.norm(tr.y.T,axis=1)
 margins=[np.min(FOV-abs(features(x)[0].reshape(-1,2))) for x in tr.y.T]
 ratios=[]
 for t,x in zip(ct,tr.y.T):
  ratios.append(float(-x@field(x,schedule(t,x))/(x@x)))
 safe.append(dict(trial=i,mode=['constant','fast_time_varying','state_dependent'][mode],initial=d.tolist(),
                  final_norm=float(norms[-1]),max_norm=float(norms.max()),sampled_min_margin=float(min(margins)),
                  sampled_min_decay_coefficient=float(min(ratios))))
 safe_curves.append(norms);safetr.append(tr.y.T)
assert max(a['max_norm'] for a in safe)<r+1e-10
assert min(a['sampled_min_decay_coefficient'] for a in safe)>.295
assert min(a['sampled_min_margin'] for a in safe)>.032
print('Trajectories completed',flush=True)

# Fixed-ratio continuation: retain ONLY validated roots on the wrong branch.
branch=[]; x=ibvs.x.copy()
for rr in np.geomspace(1e6,1e3,70):
 sol=root(lambda z:gradient(z,rr),x,tol=1e-10)
 if np.linalg.norm(sol.fun)>1e-9 or np.linalg.norm(sol.x)<.1:break
 x=sol.x
 branch.append(dict(rho=float(rr),pose_error=float(np.linalg.norm(x)),max_eigen_real=float(np.linalg.eigvals(jac_fd(lambda z:field(z,rr),x)).real.max())))
# Stopping continuation does not prove a bifurcation or nonexistence.
with (OUT/'branch.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['rho','pose_error','max_eigen_real']);w.writeheader();w.writerows(branch)

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for d in near_curves:ax[0].semilogy(times,d,color='#ad5738',alpha=.45,lw=1)
ax[0].set(xlabel='Time (s; gain k = 1)',ylabel='Distance to undesired equilibrium',title='24 perturbed starts converge to wrong pose')
for d in safe_curves:ax[1].semilogy(ct,d,color='#247b8a',alpha=.25,lw=1)
ax[1].semilogy(ct,r*np.exp(-.295*ct),'k--',label='Proven norm envelope')
ax[1].set(xlabel='Time (s; gain k = 1)',ylabel='Normalized pose-error norm',title='48 starts in the certified ball')
ax[1].legend();fig.tight_layout();fig.savefig(OUT/'trajectories.pdf');fig.savefig(OUT/'trajectories.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4))
for tag,z,marker in [('Goal',np.zeros(6),'o'),('Wrong equilibrium',xeq,'x')]:
 u=features(z)[0].reshape(-1,2);ax.scatter(u[:,0],u[:,1],label=tag,marker=marker,s=60)
ax.plot([-.8,.8,.8,-.8,-.8],[-.7,-.7,.7,.7,-.7],color='#333333')
ax.set(xlabel='Normalized image u',ylabel='Normalized image v',title='Both poses remain within the selected field of view');ax.legend();ax.set_aspect('equal');fig.tight_layout();fig.savefig(OUT/'equilibrium_image.pdf');plt.close(fig)
np.savez_compressed(OUT/'trajectories.npz',near_times=times,near_states=np.array(alltr),safe_times=ct,safe_states=np.array(safetr))
summary={'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},
 'seed':20261115,'points_goal_frame':POINTS.tolist(),'fov_half_widths':FOV.tolist(),'derivative_checks':checks,
 'ibvs_equilibrium':ibvs.x.tolist(),'hybrid_equilibrium':eq,'certificate':cert,'nearby_trials':near,'certified_ball_trials':safe,
 'continuation_validated_points':len(branch),'claims':{'equilibrium':'numerical, not interval-certified','certificate':'analytic inequalities with conservative constants','novelty':'not established','2014_reproduction':'structural reconstruction; not original adaptive schedule or original experiments'}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({'eq':eq,'certificate':cert,'near_final_max':max(a['final_distance_to_wrong_equilibrium'] for a in near),'safe_final_max':max(a['final_norm'] for a in safe),'branch_points':len(branch)},indent=2))
