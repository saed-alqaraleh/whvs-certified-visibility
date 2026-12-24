"""Analytic conservative bounds, NOT bounds estimated by sampling."""
import numpy as np
from model import POINTS,FOV

def bounds(radius,rho_max,points=POINTS,fov=FOV):
    qnorm=np.linalg.norm(points,axis=1)
    B0=np.sqrt(1+qnorm*qnorm)
    zmin=points[:,2]-B0*radius
    if np.any(zmin<=0):return {'valid':False}
    S=np.linalg.norm(points[:,:2],axis=1)+B0*radius
    B=np.sqrt(1+(qnorm+radius)**2)
    D=qnorm+radius+2
    F1=1/zmin+S/zmin**2
    F2=2/zmin**2+2*S/zmin**3
    M=float(np.linalg.norm(F1*B))
    K=float(np.linalg.norm(F2*B*B+F1*D))
    C=min(rho_max*M,np.sqrt(rho_max)/2)
    eta=C*K*radius/2
    abs_s=(abs(points[:,:2])+B0[:,None]*radius)/zmin[:,None]
    margin=float(np.min(fov-abs_s))
    return dict(valid=bool(radius<np.pi and eta<1 and margin>0),radius=radius,rho_max=rho_max,M=M,K=K,C=C,eta=eta,decay_rate=1-eta,z_min=float(zmin.min()),fov_margin=margin)

if __name__=='__main__':
 for rho in [1,25,10000]:
  for r in [.001,.01,.02,.03,.04]:print(bounds(r,rho))
