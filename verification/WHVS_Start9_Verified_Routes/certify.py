"""Outward-rounded nominal-model tube for a scheduled scalar controller."""
from pathlib import Path
import json
import numpy as np
from interval_ad import AD, I, Q, iv, real_matrix

HERE=Path(__file__).resolve().parent
STEP=I('.02')
RHO=I(50)
iv.dps=40
IDENTITY=np.array([[I(int(i==j)) for j in range(6)] for i in range(6)],dtype=object)

def cross(a,b):
    return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]

def project(box, scale=None, derivatives=False):
    if derivatives:
        x=[AD.var(z,i) for i,z in enumerate(box)]
        r=x[3:]
        theta=sum(z*z for z in r).sqrt()
        a=theta.sin()/theta
        b=(1-theta.cos())/(theta*theta)
    else:
        x=box
        r=x[3:]
        theta=iv.sqrt(sum(z**2 for z in r))
        angle=theta if scale is None else theta*scale
        a=iv.sin(angle)/theta
        b=(1-iv.cos(angle))/theta**2
    projections=[];depths=[]
    for point in Q:
        w=[-x[j]+point[j] if scale is None else point[j]-x[j]*scale for j in range(3)]
        c=cross(r,w)
        cc=cross(r,c)
        p=[w[j]-c[j]*a+cc[j]*b for j in range(3)]
        depths.append(p[2])
        projections.extend([p[0]/p[2],p[1]/p[2]])
    return projections,depths

def norm_upper(values):
    return iv.sqrt(sum((abs(z).b**2 for z in values),I(0))).b

def enclose_linear(A,b,Y):
    """Enclose A^-1 b using an arbitrary approximate inverse and Neumann bound."""
    # E and residual are intervals. Their infinity norms bound all realizations.
    E=IDENTITY-Y@A
    q=max(sum(abs(z).b for z in row).b for row in E)
    if not q<I(1):raise ValueError('interval preconditioner too wide')
    midpoint=np.linalg.solve(real_matrix(A),np.array([float(z.mid) for z in b]))
    u=np.array([I(repr(float(z))) for z in midpoint],dtype=object)
    d=Y@(b-A@u)
    # Write the error as d + E error, bounding the second term.
    ndu=max(abs(z).b for z in d)
    radius=(q*ndu/(1-q)).b
    return u+d+np.array([I([-radius,radius])]*6,dtype=object)

def data(box):
    proj,dep=project(box,derivatives=True)
    goal=[p[j]/p[2] for p in Q for j in range(2)]
    e=np.array([s.v-g for s,g in zip(proj,goal)],dtype=object)
    J=np.array([s.g for s in proj],dtype=object)
    A=IDENTITY+(J.T@J)*RHO
    g=np.array(box,dtype=object)+(J.T@e)*RHO
    Y=np.array([[I(repr(float(z))) for z in row] for row in np.linalg.inv(real_matrix(A))],dtype=object)
    v=enclose_linear(A,-g,Y)
    return proj,e,J,A,Y,v

def flow_step(box):
    center=[z.mid for z in box]
    _,_,_,_,_,v0=data(center)
    proj,e,J,A,Y,v=data(box)
    derivatives=[]
    for i in range(6):
        Ji=np.array([s.H[:,i] for s in proj],dtype=object)
        Ai=(Ji.T@J+J.T@Ji)*RHO
        rhs=-(IDENTITY[:,i]+(Ji.T@e+J.T@J[:,i])*RHO+Ai@v)
        derivatives.append(enclose_linear(A,rhs,Y))
    D=np.array(derivatives,dtype=object).T
    dx=np.array([z-c for z,c in zip(box,center)],dtype=object)
    slacks=[]
    for i,feature in enumerate(proj):
        fov=I('.8' if i%2==0 else '.7')
        rate=J[i]@v
        slacks.extend((5*(fov-feature.v)-rate,5*(fov+feature.v)+rate))
    descent=-(np.array(box,dtype=object)@v)-I('.2')*sum(z**2 for z in box)
    return (center,v0,D,dx),min(z.a for z in slacks),descent.a

def flow_box(step_data,time):
    center,v0,D,dx=step_data
    return np.array(center,dtype=object)+v0*time+(IDENTITY+D*time)@dx

def visible(box,scale=None):
    s,z=project(box,scale)
    theta_upper=norm_upper(box[3:])
    m=min((I('.8' if i%2==0 else '.7')-abs(v)).a for i,v in enumerate(s))
    depth=min(v.a for v in z)
    return m,depth,theta_upper

def cover(eval_box, upper, max_depth=16):
    """Prove strict visibility over every time/scale in a closed interval."""
    stack=[(I(0),I(upper),0)]
    margin=I(1);depth=I(10);parts=0
    while stack:
        a,b,d=stack.pop()
        m,z,t=eval_box(I([a.a,b.b]))
        if m>I('.00001') and z>I('.15') and t<I(3):
            margin=min(margin,m)
            depth=min(depth,z)
            parts+=1
        elif d<max_depth:
            mid=(a+b)/2
            stack.extend([(a,mid,d+1),(mid,b,d+1)])
        else:raise ValueError('visibility enclosure inconclusive')
    return dict(margin_lower=str(margin),depth_lower=str(depth),segments=parts)

def terminal():
    """Recheck analytic bound in radius-0.06 ball for ratio 25."""
    r=I('.06')
    curvature=[];planes=[];z_lowers=[]
    for p in Q:
        a=iv.sqrt(sum(t**2 for t in p))
        delta=r*iv.sqrt(1+a**2)
        z=p[2]-delta
        s=iv.sqrt(p[0]**2+p[1]**2)+delta
        aa=a+r
        D=(aa+iv.sqrt(aa**2+4))/2
        F1=iv.sqrt(z**2+s**2)/z**2
        F2=(s+iv.sqrt(s**2+z**2))/z**3
        curvature.append((F2*(1+aa**2)+F1*D)**2)
        for i,L in enumerate([I('.8'),I('.7')]):
            for sign in [-1,1]:
                planes.append(L*p[2]+sign*p[i]-iv.sqrt(1+L**2)*delta)
        z_lowers.append(z)
    eta=I('2.5')*iv.sqrt(sum(curvature))*r/2
    assert eta.b<I('.852') and min(t.a for t in planes)>I('.0036') and min(t.a for t in z_lowers)>I(2)
    return dict(eta_upper=str(eta.b),norm_factor_at_20ms='0.99704')

def prove(start,width,steps=22):
    initial=[I(repr(v)) for v in start]
    box=np.array([x+I([-I(width),I(width)]) for x in initial],dtype=object)
    records=[]
    for k in range(steps):
        sd,slack,descent=flow_step(box)
        if slack<=0 or descent<=0:raise ValueError("sampled scalar inequalities inconclusive")
        rec=cover(lambda t:visible(flow_box(sd,t)),STEP)
        box=flow_box(sd,STEP)
        rec['box']=[str(v) for v in box]
        rec['image_slack_lower']=str(slack)
        rec['descent_slack_lower']=str(descent)
        records.append(rec)
    radial=cover(lambda t:visible(box,t),I(1))
    upper=norm_upper(box)
    n=0
    while upper>I('.06'):
        n+=1
        upper=(upper*I('.98')).b
    return dict(start=start,half_width=width,initial_ratio_50_updates=steps,
                updates_at_ratio_zero=n,radial=radial,tube=records,terminal_entry_norm_upper=str(upper))

def main():
    import sys
    index=int(sys.argv[1]) if len(sys.argv)>1 else 0
    start=json.loads((HERE/'starts.json').read_text())[index]
    cert=terminal()
    for width in ['.0000001','.00000001','.000000001']:
        try:
            result=prove(start['initial'],width,steps=22 if index in (0,1,2,3,8) else 27)
        except ValueError as e:
            print(width,str(e),flush=True)
        else:
            print('certified',width,result['updates_at_ratio_zero'],result['radial'],flush=True)
            break
    else:raise RuntimeError('no neighborhood proved')
    (HERE/f'certificate_{index}.json').write_text(json.dumps(dict(terminal=cert,route=result),indent=2))

if __name__=='__main__':
    main()
