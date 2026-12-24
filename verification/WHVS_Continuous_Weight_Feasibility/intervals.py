"""Numerical polynomial sign partition for the scalar controller."""
import numpy as np
from numpy.polynomial.polynomial import polymul, polyroots, polyval


def feasible_intervals(x, J, error, A, lower, cap):
    """Closed candidate intervals on [0, cap], including isolated contacts.

    Uses floating point spectral decomposition and polynomial root isolation
    by numerical roots. This is not interval arithmetic.
    """
    lambdas, U = np.linalg.eigh(J.T @ J)
    lambdas = np.maximum(lambdas, 0)
    left = A @ U
    a = U.T @ x
    b = U.T @ (J.T @ error)
    cuts = [0.] + [float(k) for k in [1,10,25,100,1000] if k < cap] + [float(cap)]
    intervals = []
    for lo, hi in zip(cuts,cuts[1:]):
        span = hi-lo
        scale = 1+hi*lambdas
        factors = np.column_stack(((1+lo*lambdas)/scale,span*lambdas/scale))
        numerator = np.column_stack(((a+lo*b)/scale,span*b/scale))
        denominator = np.array([1.])
        for factor in factors:
            denominator = polymul(denominator,factor)
        coefficients = -np.outer(lower,np.pad(denominator,(0,7-len(denominator))))
        for j in range(6):
            term = numerator[j]
            for k in range(6):
                if k!=j:
                    term = polymul(term,factors[k])
            coefficients -= np.outer(left[:,j],np.pad(term,(0,7-len(term))))
        norms=np.max(abs(coefficients),axis=1)
        normalized=coefficients/np.where(norms>0,norms,1)[:,None]
        knots = [0.,1.]
        for polynomial in normalized:
            knots.extend(float(r.real) for r in polyroots(polynomial)
                         if abs(r.imag)<1e-7 and 0<r.real<1)
        knots=np.unique(knots)
        def passes(t):
            return bool(np.all(polyval(t,normalized.T)>=-2e-12))
        for j,l in enumerate(knots):
            if passes(l):
                intervals.append([lo+span*l,lo+span*l])
            if j+1<len(knots):
                r=knots[j+1]
                if passes((l+r)/2):
                    intervals.append([lo+span*l,lo+span*r])
    merged=[]
    for lo,hi in intervals:
        if merged and lo<=merged[-1][1]+1e-11:
            merged[-1][1]=max(merged[-1][1],hi)
        else:
            merged.append([lo,hi])
    return merged


def velocity(x,J,error,ratio):
    return -np.linalg.solve(np.eye(6)+ratio*(J.T@J),x+ratio*(J.T@error))
