"""Connect validated parameter segments by enclosing the same endpoint root."""
from decimal import Decimal
import json
import numpy as np
from scipy.optimize import root
from interval_ad import I, validate_parameter_segment, validate_root, endpoint_in_segment
from run import OUT, SEED
from model import error_jac

def refine(epsilon, seed):
    def residual(x):
        error,jac=error_jac(x)
        return jac.T@error+float(epsilon)*x
    result=root(residual,seed,tol=1e-11)
    assert np.linalg.norm(result.fun)<1e-11
    return result.x

def main():
    step=Decimal('0.00000020')
    lower=Decimal('0.00010000')
    center=SEED
    segments=[]
    endpoints=[]
    for index in range(20):
        upper=lower+step
        middle=(lower+upper)/2
        center=refine(middle,center)
        segment=validate_parameter_segment(center,str(middle),1.000001e-7)
        if not segment['valid']:
            break
        left=endpoints[-1] if endpoints else validate_root(refine(lower,center),str(lower),1e-10)
        right=validate_root(refine(upper,center),str(upper),1e-10)
        assert left['valid'] and right['valid']
        assert endpoint_in_segment(left,segment,lower) and endpoint_in_segment(right,segment,upper)
        if not endpoints:
            endpoints.append(left)
        endpoints.append(right)
        segment.update(connected_from=str(lower),connected_through=str(upper))
        segments.append(segment)
        lower=upper
    assert segments
    output=dict(segments=segments,shared_endpoint_certificates=endpoints,
                eps_range=[segments[0]['connected_from'],segments[-1]['connected_through']])
    (OUT/'linked.json').write_text(json.dumps(output,indent=2))
    print(len(segments),output['eps_range'])

if __name__=='__main__':
    main()
