"""Second-order interval automatic differentiation; six pose variables.
Uses mpmath interval arithmetic. Exact decimal input geometry. No finite differences.
"""
from mpmath import iv
import numpy as np
iv.dps=35
N=6
I=iv.mpf

def interval(x):
 if hasattr(x,'_mpi_'): return x
 return I(str(x))

def zeros(shape):
 a=np.empty(shape,dtype=object)
 for ix in np.ndindex(shape):a[ix]=I(0)
 return a

class AD:
 def __init__(self,v,g=None,H=None):
  self.v=interval(v);self.g=zeros((N,)) if g is None else g;self.H=zeros((N,N)) if H is None else H
 @staticmethod
 def var(v,j):
  a=AD(v);a.g[j]=I(1);return a
 def __add__(self,b):
  if not isinstance(b,AD):b=AD(b)
  return AD(self.v+b.v,self.g+b.g,self.H+b.H)
 __radd__=__add__
 def __neg__(self):return AD(-self.v,-self.g,-self.H)
 def __sub__(self,b):return self+-b if isinstance(b,AD) else self+(-interval(b))
 def __rsub__(self,b):return -self+b
 def __mul__(self,b):
  if not isinstance(b,AD):
   b=interval(b);return AD(self.v*b,self.g*b,self.H*b)
  return AD(self.v*b.v,self.g*b.v+b.g*self.v,self.H*b.v+b.H*self.v+np.outer(self.g,b.g)+np.outer(b.g,self.g))
 __rmul__=__mul__
 def unary(self,v,d,dd):return AD(v,self.g*d,self.H*d+np.outer(self.g,self.g)*dd)
 def inv(self):return self.unary(1/self.v,-1/self.v**2,2/self.v**3)
 def __truediv__(self,b):return self*b.inv() if isinstance(b,AD) else self*(1/interval(b))
 def __rtruediv__(self,b):return self.inv()*b
 def sin(self):return self.unary(iv.sin(self.v),iv.cos(self.v),-iv.sin(self.v))
 def cos(self):return self.unary(iv.cos(self.v),-iv.sin(self.v),-iv.cos(self.v))
 def sqrt(self):
  q=iv.sqrt(self.v);return self.unary(q,1/(2*q),-1/(4*q**3))

Q=[[I(v) for v in row] for row in [['0.66','-0.43','2.49'],['1.66','-0.43','2.49'],['1.28','-0.81','2.49'],['0.97','-1.31','2.18']]]

def energy(box,eps):
 x=[AD.var(v,j) for j,v in enumerate(box)];r=x[3:];theta=sum(v*v for v in r).sqrt()
 a=theta.sin()/theta;b=(1-theta.cos())/(theta*theta)
 # R^T q = q - a r cross q + b r cross (r cross q)
 def cross(v,w):return [v[1]*w[2]-v[2]*w[1],v[2]*w[0]-v[0]*w[2],v[0]*w[1]-v[1]*w[0]]
 E=AD(0);depth=[];margins=[]
 for q in Q:
  w=[-x[j]+q[j] for j in range(3)]
  c=cross(r,w);cc=cross(r,c)
  p=[w[j]-a*c[j]+b*cc[j] for j in range(3)]
  depth.append(p[2].v)
  for j,fov in [(0,I('.8')),(1,I('.7'))]:
   s=p[j]/p[2];e=s-q[j]/q[2];E=E+e*e/2
   margins.extend([fov-s.v,fov+s.v])
 E=E+sum(v*v for v in x)*interval(eps)/2
 return E,depth,margins

def upper(a):return float(a.b)
def lower(a):return float(a.a)
def mid(a):return (float(a.a)+float(a.b))/2

def real_matrix(A):return np.vectorize(mid)(A).astype(float)

def spd_ldl(H):
 n=len(H);L=zeros((n,n));D=[]
 for i in range(n):
  for j in range(i):
   L[i,j]=(H[i,j]-sum((L[i,k]*L[j,k]*D[k] for k in range(j)),I(0)))/D[j]
  d=H[i,i]-sum((L[i,k]**2*D[k] for k in range(i)),I(0))
  if lower(d)<=0:return False,[str(v) for v in D+[d]]
  D.append(d);L[i,i]=I(1)
 return True,[str(v) for v in D]

def validate_root(center,eps,width=1e-8):
 c=[I(repr(float(v))) for v in center];box=[v+I([-width,width]) for v in c]
 E,depth,margins=energy(box,I(str(eps)));E0,_,_=energy(c,I(str(eps)))
 Y=np.linalg.inv(real_matrix(E.H));Y=np.array([[I(repr(float(v))) for v in row] for row in Y],dtype=object)
 B=np.eye(6,dtype=object)-Y@E.H
 correction=-Y@E0.g+B@np.array([I([-width,width]) for _ in range(6)],dtype=object)
 inclusion=all(lower(v)>-width and upper(v)<width for v in correction)
 contraction=max(sum(max(abs(lower(v)),abs(upper(v))) for v in row) for row in B)
 spd,piv=spd_ldl(E.H)
 return dict(valid=bool(inclusion and contraction<1 and spd and min(map(lower,depth))>0 and min(map(lower,margins))>0),
             center=[float(v) for v in center],epsilon=str(eps),half_width=width,
             krawczyk_correction=[str(v) for v in correction],contraction_inf=float(contraction),
             positive_ldl=spd,ldl_pivots=piv,depth_lower=min(map(lower,depth)),fov_margin_lower=min(map(lower,margins)))

def energy_cayley(box,eps,base,transform=None):
 """Exact rational local rotation chart: R=R_base Cayley(c).
 Variables are y=[C-C_base,c]. The physical energy is unchanged.
 """
 zvars=[AD.var(v,j) for j,v in enumerate(box)]
 y=zvars if transform is None else [sum(zvars[j]*I(repr(float(transform[i,j]))) for j in range(6)) for i in range(6)]
 c=y[3:]
 rb=[I(repr(float(v))) for v in base[3:]];tb=iv.sqrt(sum(v*v for v in rb))
 wb=iv.cos(tb/2);vb=[iv.sin(tb/2)*v/tb for v in rb]
 cb=[I(repr(float(v))) for v in base[:3]]
 def cross(v,w):return [v[1]*w[2]-v[2]*w[1],v[2]*w[0]-v[0]*w[2],v[0]*w[1]-v[1]*w[0]]
 den=1+sum(v*v for v in c)
 E=AD(0);depth=[];margins=[]
 for q in Q:
  # R_base^T (Q-C), using unit quaternion constants.
  w=[-y[j]+q[j]-cb[j] for j in range(3)]
  # AD on the left of interval products is essential with mpmath.
  vbw=[w[2]*vb[1]-w[1]*vb[2],w[0]*vb[2]-w[2]*vb[0],w[1]*vb[0]-w[0]*vb[1]]
  vv=[vbw[2]*vb[1]-vbw[1]*vb[2],vbw[0]*vb[2]-vbw[2]*vb[0],vbw[1]*vb[0]-vbw[0]*vb[1]]
  w=[w[j]-vbw[j]*(2*wb)+vv[j]*2 for j in range(3)]
  cw=cross(c,w);ccw=cross(c,cw)
  p=[w[j]+(ccw[j]-cw[j])*2/den for j in range(3)]
  depth.append(p[2].v)
  for j,fov in [(0,I('.8')),(1,I('.7'))]:
   s=p[j]/p[2];e=s-q[j]/q[2];E=E+e*e/2;margins.extend([fov-s.v,fov+s.v])
 w=(AD(wb)-sum(c[j]*vb[j] for j in range(3)))/den.sqrt()
 z=iv.sqrt(1-w.v*w.v)
 theta=w.unary(iv.atan2(z,w.v),-1/z,-w.v/z**3)*2
 P=(sum((y[j]+cb[j])*(y[j]+cb[j]) for j in range(3))+theta*theta)/2
 return E+P*interval(eps),depth,margins,P

def validate_cayley(base,eps,width=1e-6):
 box=[I([-width,width]) for _ in range(6)]
 E,dep,mar,P=energy_cayley(box,eps,base);E0,_,_,_=energy_cayley([I(0)]*6,eps,base)
 Y=np.array([[I(repr(float(v))) for v in row] for row in np.linalg.inv(real_matrix(E0.H))],dtype=object)
 B=np.eye(6,dtype=object)-Y@E.H;K=-Y@E0.g+B@np.array(box,dtype=object)
 incl=all(lower(v)>-width and upper(v)<width for v in K)
 q=max(sum(max(abs(lower(v)),abs(upper(v))) for v in row) for row in B)
 spd,piv=spd_ldl(E.H)
 return dict(valid=bool(incl and q<1 and spd and min(map(lower,dep))>0 and min(map(lower,mar))>0),base=list(map(float,base)),epsilon=str(eps),chart='C_offset_and_local_Cayley',half_width=width,krawczyk=[str(v) for v in K],contraction_inf=float(q),positive_ldl=spd,pivots=piv,depth_lower=min(map(lower,dep)),margin_lower=min(map(lower,mar)))

def validate_parameter_segment(base,eps_mid,eps_half,delta=1e-6):
 """Uniform parametric Krawczyk enclosure about an affine predictor in a
 whitened local Cayley chart. Every epsilon in the interval is covered.
 """
 E0,_,_,P0=energy_cayley([I(0)]*6,eps_mid,base)
 S=np.linalg.inv(np.linalg.cholesky(real_matrix(E0.H)).T)
 E0,_,_,P0=energy_cayley([I(0)]*6,eps_mid,base,S)
 H0=real_matrix(E0.H);Y0=np.linalg.inv(H0);Y0=(Y0+Y0.T)/2
 Y=np.array([[I(repr(float(v))) for v in row] for row in Y0],dtype=object)
 slope=-Y0@np.array([mid(v) for v in P0.g])
 ss=np.array([I(repr(float(v))) for v in slope],dtype=object)
 t=I([-eps_half,eps_half]);ep=I(str(eps_mid))+t
 Z=[v*t for v in ss];X=[v+I([-delta,delta]) for v in Z]
 EZ,_,_,PZ=energy_cayley(Z,ep,base,S)
 EX,dep,mar,PX=energy_cayley(X,ep,base,S)
 # G(z(t),epsilon(t)) = G(0,eps0)+integral (H*s+grad P) dt.
 residual=E0.g+(EZ.H@ss+PZ.g)*t
 B=np.eye(6,dtype=object)-Y@EX.H
 correction=-Y@residual+B@np.array([I([-delta,delta])]*6,dtype=object)
 incl=all(lower(v)>-delta and upper(v)<delta for v in correction)
 q=max(sum(max(abs(lower(v)),abs(upper(v))) for v in row) for row in B)
 spd,piv=spd_ldl(EX.H)
 return dict(valid=bool(incl and q<1 and spd and min(map(lower,dep))>0 and min(map(lower,mar))>0),
  base=list(map(float,base)),transform=S.tolist(),slope=slope.tolist(),epsilon_mid=str(eps_mid),epsilon_half=str(eps_half),
  delta_half_width=delta,correction=[str(v) for v in correction],contraction_inf=float(q),positive_ldl=spd,
  pivots=piv,depth_lower=min(map(lower,dep)),margin_lower=min(map(lower,mar)))

def endpoint_in_segment(point, segment, epsilon):
    """Enclose a certified principal rotation-vector root in a segment chart."""
    width = point['half_width']
    box = [I(repr(v))+I([-width,width]) for v in point['center']]
    base = [I(repr(v)) for v in segment['base']]
    def quaternion(r):
        angle = iv.sqrt(sum(v*v for v in r))
        return iv.cos(angle/2), np.array([iv.sin(angle/2)*v/angle for v in r],dtype=object)
    bw,bv=quaternion(base[3:])
    qw,qv=quaternion(box[3:])
    relative_scalar=bw*qw+sum(bv*qv)
    relative_vector=qv*bw-bv*qw-np.cross(bv,qv)
    local=np.array([box[j]-base[j] for j in range(3)]+[v/relative_scalar for v in relative_vector],dtype=object)
    transform=iv.matrix([[I(repr(v)) for v in row] for row in segment['transform']])
    coordinates=iv.inverse(transform)*iv.matrix(list(local))
    offset=I(str(epsilon))-I(segment['epsilon_mid'])
    delta=I(repr(segment['delta_half_width']))
    return (relative_scalar.a>0 and abs(offset).b<I(segment['epsilon_half']).a and
            all(abs(coordinates[j]-I(repr(segment['slope'][j]))*offset).b<delta.a for j in range(6)))
