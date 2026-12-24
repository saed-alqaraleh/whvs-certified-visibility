"""Verify an interval-valued policy for the difficult start 9."""
import json
from pathlib import Path
import numpy as np
from certify import (I, Q, IDENTITY, STEP, project, real_matrix, enclose_linear,
                     visible, cover, norm_upper, terminal)
HERE=Path(__file__).resolve().parent

def data(box,rho):
    proj,_=project(box,derivatives=True)
    e=np.array([s.v-Q[i//2][i%2]/Q[i//2][2] for i,s in enumerate(proj)],dtype=object)
    J=np.array([s.g for s in proj],dtype=object)
    B=J.T@J
    b=J.T@e
    A=IDENTITY+B*rho
    Y=np.array([[I(repr(float(w))) for w in r] for r in np.linalg.inv(real_matrix(A))],dtype=object)
    v=enclose_linear(A,-(np.array(box,dtype=object)+b*rho),Y)
    return proj,e,J,B,b,A,Y,v

def enclosure(box,weight,center=None):
    center=[z.mid for z in box] if center is None else center
    middle=weight.mid
    v0=data(center,middle)[-1]
    proj,e,J,B,b,A,Y,v=data(box,weight)
    dx=np.array([z-c for z,c in zip(box,center)],dtype=object)
    for _ in range(2):
        derivatives=[]
        for i in range(6):
            Ji=np.array([s.H[:,i] for s in proj],dtype=object)
            rhs=-(IDENTITY[:,i]+(Ji.T@(e+J@v)+J.T@(J[:,i]+Ji@v))*weight)
            derivatives.append(enclose_linear(A,rhs,Y))
        Dx=np.array(derivatives,dtype=object).T
        Dr=enclose_linear(A,-(b+B@v),Y)
        dv_weight=Dr*(weight-middle)
        v=v0+Dx@dx+dv_weight
    slacks=[]
    for i,s in enumerate(proj):
        edge=I('.8' if i%2==0 else '.7')
        rate=J[i]@v
        slacks.extend((5*(edge-s.v)-rate,5*(edge+s.v)+rate))
    descent=-np.array(box,dtype=object)@v-I('.2')*sum(z**2 for z in box)
    if min(z.a for z in slacks)<=0 or descent.a<=0:
        raise ValueError('sample inequalities undecided')
    def at(t):
        return np.array(center,dtype=object)+(v0+dv_weight)*t+(IDENTITY+Dx*t)@dx
    return at,min(z.a for z in slacks),descent.a,(center,v0,Dx,dv_weight)

def prove(start,width,band,steps,free_steps):
    box=np.array([I(repr(x))+I([-I(width),I(width)]) for x in start],dtype=object)
    records=[]
    for k in range(steps):
        try:
            low=I(50)-I(band) if k<free_steps else I(50)
            weights=I([low.a,I(50).b])
            at,slack,descent,_=enclosure(box,weights)
            m=cover(lambda t:visible(at(t)),STEP)
            box=at(STEP)
            m.update(weights=str(weights),image_slack=str(slack),descent_slack=str(descent),
                     successor=[str(w) for w in box])
            records.append(m)
        except (ValueError,AssertionError) as err:
            raise ValueError(f'update {k}: {err}') from err
    m=cover(lambda t:visible(box,t),I(1))
    bound=norm_upper(box)
    count=0
    while bound>I('.06'):
        count+=1
        bound=(bound*I('.98')).b
    return dict(half_width=width,band=band,free_steps=free_steps,first_phase=records,
                radial=m,radial_updates=count,terminal_entry_norm=str(bound),
                terminal=terminal(),start=start)

def main():
    start=json.loads((HERE/'starts.json').read_text())[9]['initial']
    trials=[('1e-6','1e-5',27,27),('1e-6','1e-5',26,3),
            ('1e-6','1e-6',25,3),('5e-7','1e-5',26,3),
            ('1e-7','1e-5',27,27),('1e-7','1e-5',27,3),
            ('1e-7','1e-6',27,27),('2e-7','1e-5',27,3),('1e-6','1e-8',25,3)]
    outcomes=[]
    for w,b,n,k in trials:
        try:
            result=prove(start,w,b,n,k)
        except (ValueError,AssertionError) as err:
            row=dict(half_width=w,band=b,steps=n,free_steps=k,status='inconclusive',reason=str(err))
        else:
            row=dict(half_width=w,band=b,steps=n,free_steps=k,status='certified')
            (HERE/f'certificate_{len(outcomes)}.json').write_text(json.dumps(result,indent=2))
        outcomes.append(row)
        print(row,flush=True)
        (HERE/'trials.json').write_text(json.dumps(outcomes,indent=2))

if __name__=='__main__':
    main()
