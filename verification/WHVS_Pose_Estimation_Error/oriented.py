"""Outward-rounded moving-basis propagation for the start-9 guard."""
import json
import numpy as np
from guard import enclosure, HERE
from certify import I, iv, IDENTITY, STEP, real_matrix, cover, visible, norm_upper, terminal

def interval_array(a):
    return np.array([[I(repr(float(z))) for z in row] for row in a],dtype=object)

def symmetric(radius):
    return I([-radius,radius])

def point_mid(z):
    return z.mid

def matrix_inverse(A):
    """mpmath interval inverse, with interval rather than float coefficients."""
    inv=iv.inverse(iv.matrix(A.tolist()))
    return np.array([[inv[i,j] for j in range(6)] for i in range(6)],dtype=object)

def prove(start,width,band,steps=26,free=None,basis_mode="transport",schedule=None):
    center=np.array([I(repr(z)) for z in start],dtype=object)
    basis=IDENTITY.copy()
    coords=np.array([symmetric(I(width).b)]*6,dtype=object)
    records=[]
    for k in range(steps):
        try:
            if schedule is None:
                rho=I([(I(50)-I(band)).a if free is None or k<free else I(50).a,I(50).b])
            else:
                lo,hi=schedule[k]
                rho=I([I(lo).a,I(hi).b])
            hull=center+basis@coords
            _,slack,descent,(_,velocity,D,weight_error)=enclosure(hull,rho,center)
            def at(t):
                return center+(velocity+weight_error)*t+((IDENTITY+D*t)@basis)@coords
            record=cover(lambda t:visible(at(t)),STEP)
            # The floating midpoint chooses coordinates. Propagation uses the interval inverse
            # of the actual decimal basis, without assuming exact orthogonality.
            transition=(IDENTITY+D*STEP)@basis
            next_basis=interval_array(real_matrix(transition)) if basis_mode=="transport" else IDENTITY.copy()
            inverse=matrix_inverse(next_basis)
            next_nominal=center+velocity*STEP
            next_center=np.array(list(map(point_mid,next_nominal)),dtype=object)
            next_coords=inverse@(next_nominal-next_center+weight_error*STEP)+(inverse@transition)@coords
            coords=np.array([symmetric(abs(z).b) for z in next_coords],dtype=object)
            basis,center=next_basis,next_center
            record.update(ratio=str(rho),constraint_slack=str(slack),descent_slack=str(descent),
                          center=[str(z) for z in center],basis=[[str(z) for z in row] for row in basis],
                          coordinate_bounds=[str(z) for z in coords])
            records.append(record)
        except (ValueError,AssertionError,ZeroDivisionError) as e:
            raise ValueError(f'update {k}: {e}') from e
    hull=center+basis@coords
    radial=cover(lambda t:visible(hull,t),I(1))
    radius=norm_upper(hull)
    n=0
    while radius>I('.06'):
        n+=1
        radius=(radius*I('.98')).b
    return dict(start=start,half_width=width,band=band,free_steps=steps if free is None else free,
                certificate=records,radial=radial,radial_updates=n,terminal=terminal())

def main():
    start=json.loads((HERE/'starts.json').read_text())[9]['initial']
    trials=[
      ('1e-7','1e-5',26,None),('1.25e-7','1e-6',26,None),('2e-7','1e-5',26,None),('5e-7','1e-6',26,3),('1e-6','1e-6',26,3),('1e-6','1e-4',26,3),
      ('1e-6','.001',26,None),('1e-6','.01',26,None),
      ('1e-5','.001',26,None),('1e-5','.01',26,None),
      ('1e-4','.001',26,None),('1e-6','.1',26,3),
      ('1e-6','1',26,1)]
    rows=[]
    for i,(w,b,n,f) in enumerate(trials):
        row=dict(index=i,half_width=w,band=b,steps=n,free=f)
        try:
            c=prove(start,w,b,n,f)
        except (ValueError,AssertionError,ZeroDivisionError) as err:
            row.update(status='inconclusive',reason=str(err))
        else:
            row.update(status='certified',radial_updates=c['radial_updates'])
            (HERE/f'certificate_{i}.json').write_text(json.dumps(c,indent=2))
        rows.append(row)
        (HERE/'trials.json').write_text(json.dumps(rows,indent=2))
        print(row,flush=True)

if __name__=='__main__':
    main()
