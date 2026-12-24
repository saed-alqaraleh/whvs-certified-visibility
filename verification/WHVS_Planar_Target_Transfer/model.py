"""2014-style pose-error weighted least squares in a goal-camera chart.
Camera pose: C (metres, normalized by 1 m), R=Exp(r^) camera-to-goal.
Landmarks Q are expressed in goal-camera coordinates. Ideal static pinhole model.
"""
import numpy as np
from scipy.spatial.transform import Rotation
WORLD_POINTS=np.array([[0.,0.,0.],[1.,0.,0.],[.62,.38,0.],[.31,.88,.31]])
WORLD_GOAL_CENTER=np.array([-.66,-.43,2.49])
WORLD_GOAL_ROTATION=np.diag([1.,-1.,-1.])
POINTS=(WORLD_POINTS-WORLD_GOAL_CENTER)@WORLD_GOAL_ROTATION
FOV=np.array([.8,.7])

def skew(a):
    x,y,z=a
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

def jl(r):
    t=np.linalg.norm(r); S=skew(r)
    if t<1e-5:
        return np.eye(3)+(0.5-t*t/24)*S+(1/6-t*t/120)*(S@S)
    return np.eye(3)+(1-np.cos(t))/t**2*S+(t-np.sin(t))/t**3*(S@S)

def features(x,points=POINTS):
    R=Rotation.from_rotvec(x[3:]).as_matrix()
    p=(points-x[:3])@R
    return (p[:,:2]/p[:,2,None]).ravel(),p

def image_jacobian(x,points=POINTS):
    s,p=features(x,points)
    R=Rotation.from_rotvec(x[3:]).as_matrix(); Jr=jl(-x[3:])
    J=[]
    for b in p:
        X,Y,Z=b
        D=np.array([[1/Z,0,-X/Z**2],[0,1/Z,-Y/Z**2]])
        J.append(D@np.column_stack((-R.T,skew(b)@Jr)))
    return np.vstack(J)

def error_jac(x,points=POINTS):
    s,p=features(x,points)
    sd,_=features(np.zeros(6),points)
    return s-sd,image_jacobian(x,points)

def field(x,rho,points=POINTS):
    e,J=error_jac(x,points)
    return -np.linalg.solve(np.eye(6)+rho*J.T@J,x+rho*J.T@e)

def gradient(x,rho):
    e,J=error_jac(x)
    return x/rho+J.T@e

def jac_fd(fun,x,h=1e-5):
    return np.column_stack([(fun(x+h*np.eye(6)[j])-fun(x-h*np.eye(6)[j]))/(2*h) for j in range(6)])

def pose_velocity_map(x):
    R=Rotation.from_rotvec(x[3:]).as_matrix()
    P=np.zeros((6,6)); P[:3,:3]=R; P[3:,3:]=np.linalg.solve(jl(x[3:]),R)
    return P

def interaction_matrix(x):
    s,p=features(x); rows=[]
    for (u,w),(_,_,z) in zip(s.reshape(-1,2),p):
        rows.extend([[-1/z,0,u/z,u*w,-(1+u*u),w], [0,-1/z,w/z,1+w*w,-u*w,-u]])
    return np.array(rows)
