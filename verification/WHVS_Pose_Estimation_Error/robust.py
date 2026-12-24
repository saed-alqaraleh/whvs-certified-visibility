"""Interval reachability with a fresh bounded pose-chart error at each sample."""
import json
import sys
from decimal import Decimal
import numpy as np
from interval_ad import Q
from oriented import interval_array, symmetric, matrix_inverse
from guard import enclosure, HERE
from certify import I, IDENTITY, STEP, real_matrix, cover, visible, norm_upper, terminal, iv

def lower(s):
    return I(s.split(',')[0][1:])

def prove(case,trans_bound,rot_bound):
    c=json.loads((HERE/(case+'_route.json')).read_text())
    if case=='planar':
        Q[:]=[[I(v) for v in row] for row in c['geometry']]
    error=np.array([symmetric(I(trans_bound).b)]*3+[symmetric(I(rot_bound).b)]*3,dtype=object)
    error_norm=norm_upper(error)
    center=np.array([I(repr(z)) for z in c['start']],dtype=object)
    basis=IDENTITY.copy()
    coords=np.array([symmetric(I(c['half_width']).b)]*6,dtype=object)
    records=[]
    for step,(lo,hi) in enumerate(c['schedule']):
        try:
            rho=I([I(lo).a,I(hi).b])
            hull=center+basis@coords
            # The interval solve is evaluated on every possible estimated pose.
            _,_,_,(_,v0,D,dv_weight)=enclosure(hull+error,rho,center)
            # Held true pose uses its own initial value, not the estimate.
            disturbances=dv_weight+D@error
            def at(t):
                return center+(v0+disturbances)*t+((IDENTITY+D*t)@basis)@coords
            row=cover(lambda t:visible(at(t)),STEP)
            transition=(IDENTITY+D*STEP)@basis
            new_basis=interval_array(real_matrix(transition))
            inverse=matrix_inverse(new_basis)
            nominal=center+v0*STEP
            new_center=np.array([z.mid for z in nominal],dtype=object)
            moved=inverse@(nominal-new_center+disturbances*STEP)+(inverse@transition)@coords
            coords=np.array([symmetric(abs(z).b) for z in moved],dtype=object)
            basis,center=new_basis,new_center
            row.update(center=[str(z) for z in center],basis=[[str(z) for z in r] for r in basis],
                       coordinates=[str(z) for z in coords])
            records.append(row)
        except (ValueError,AssertionError,ZeroDivisionError) as exc:
            raise ValueError(f'initial update {step}: {exc}') from exc
    hull=center+basis@coords
    # At rho=0, true pose lies on the ideal radial path plus an error
    # in the original componentwise error box, throughout each hold.
    try:
        radial=cover(lambda t:visible(hull,t),I(1))
    except ValueError as exc:
        raise ValueError(f'radial reference: {exc}') from exc
    r_t=norm_upper(error[:3]);r_r=norm_upper(error[3:])
    cam=norm_upper(hull[:3])
    qmax=max(norm_upper(row) for row in Q)
    p_shift=(r_t+(qmax+cam)*r_r).b
    base_depth=lower(radial['depth_lower'])
    base_margin=lower(radial['margin_lower'])
    true_depth=(base_depth-p_shift).a
    margin_num=(base_margin*base_depth-iv.sqrt(I('1.64'))*p_shift).a
    assert norm_upper(hull[3:])+r_r<I(3)
    if true_depth<=I('.15') or margin_num<=0:
        raise ValueError('radial perturbation bound undecided')
    radial_margin=(margin_num/(qmax+cam+p_shift)).a
    # Keep the prescribed number of radial updates unchanged.
    scale=I('.98')**c['radial_updates']
    radius=(scale*norm_upper(hull)+(1-scale)*error_norm).b
    # If ||x|| <= R and ||delta|| <= E, the estimate stays in B_0.06.
    # Fixed weight 25 gives v=-estimate+w, ||w|| <= 0.852||estimate||.
    R=I('.06')-error_norm
    factor=I('.99704')
    forcing=I('.03704')*error_norm
    lim=(forcing/(1-factor)).b
    if radius>=R.a or lim>=R.a:
        raise ValueError('terminal entry/invariance undecided')
    local=terminal()
    return dict(case=case,translation_per_coordinate=trans_bound,rotation_per_coordinate=rot_bound,
                initial_box_half_width=c['half_width'],hold_records=records,
                radial_updates=c['radial_updates'],radial_margin_lower=str(radial_margin),
                entry_norm_upper=str(radius),error_norm_upper=str(error_norm),
                terminal_radius_lower=str(R.a),ultimate_pose_norm_upper=str(lim),terminal=local)

def main():
    case=sys.argv[1]
    rows=[]
    if 'refine' in sys.argv:
        key=case+'_refined'
        bounds=[(z,z) for z in (['2e-7','4e-7','6e-7','8e-7'] if case=='case1'
                               else ['2e-6','4e-6','6e-6','8e-6'])]
    else:
        key=case
        bounds=[(z,z) for z in ['1e-9','1e-8','1e-7','1e-6','1e-5','1e-4']]
        bounds += [('1e-6','0'),('1e-5','0'),('0','1e-6'),('0','1e-5')]
    for i,(a,b) in enumerate(bounds):
        row=dict(translation_m=a,rotation_rad=b)
        try:s=prove(case,a,b)
        except (ValueError,AssertionError,ZeroDivisionError) as exc:
            row.update(status='inconclusive',reason=str(exc))
        else:
            row.update(status='certified',ultimate_pose_norm_upper=s['ultimate_pose_norm_upper'])
            (HERE/f'{key}_certificate_{i}.json').write_text(json.dumps(s,indent=2))
        rows.append(row)
        (HERE/f'{key}_trials.json').write_text(json.dumps(rows,indent=2))
        print(case,row,flush=True)

if __name__=='__main__':main()
