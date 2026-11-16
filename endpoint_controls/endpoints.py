"""Large-amplitude branch endpoints from separated exponential reflections.

The formulas describe the limiting scattering problem, not global continuation.
Conventions: slopes (s,-rho*s), charges squared (rho,1), phi0=0, d=2.
"""
import math
from numbers import Integral, Real
import numpy as np
from scipy.optimize import brentq


def nu_of(value):
    return (math.sqrt(1 + 4 * value) - 1) / 2


def positive_integer(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError('Require a positive integer node count')
    return int(n)


def positive_ratio(rho):
    if isinstance(rho, bool) or not isinstance(rho, Real) or not math.isfinite(rho) or rho <= 0:
        raise ValueError('Require a finite positive slope ratio')
    return float(rho)


def endpoint_side(side):
    if isinstance(side, bool) or not isinstance(side, Integral) or side not in (-1, 1):
        raise ValueError('Require side=+1 or -1')
    return int(side)


def symmetric_endpoint(n):
    n = positive_integer(n)
    beta = math.pi / (2 * n + 2)
    p = np.sin((2 * np.arange(1, n + 2) - 1) * beta)
    eta = .25 * math.exp(-4 * math.sin(beta) * np.sum(p * np.log(p)))
    return nu_of(2 / math.tan(beta)**2), eta


def endpoint(rho, n, side=1):
    rho = positive_ratio(rho)
    n = positive_integer(n)
    side = endpoint_side(side)
    sigma = 0 if n % 2 else side
    def angle(s):
        return ((n+1+sigma) * math.atan(2/s)
                + (n+1-sigma) * math.atan(2/(rho*s)) - math.pi)
    upper = 4 * (n+1) * max(1., 1/rho)
    s = brentq(angle, 1e-8, upper, xtol=1e-14)
    slopes = np.array([s, -rho*s])
    charges2 = np.array([rho, 1.])
    kappas = np.hypot(2., slopes)
    normals = np.column_stack((2/kappas, slopes/kappas))
    velocity = np.array([1., 0.])
    impulse = np.zeros(2)
    log_eta = -2*math.log(rho+1)
    for j in range(n+1):
        a = (j + (side < 0)) % 2
        p = float(velocity @ normals[a])
        if p <= 0:
            raise ArithmeticError('Invalid reflection itinerary')
        log_eta -= 4*p/kappas[a]*math.log(p*p/charges2[a])
        impulse += p*normals[a]
        velocity -= 2*p*normals[a]
    if np.max(abs(velocity-[-1., 0.])) > 1e-10:
        raise ArithmeticError('Final velocity fails horizon matching')
    return {'rho':rho, 'n':n, 'side':side, 's':s,
            'nu':nu_of(rho*s*s/2), 'eta':math.exp(log_eta),
            'velocity_error':float(np.max(abs(velocity-[-1., 0.]))),
            'impulse_error':float(np.max(abs(impulse-[1., 0.])))}


def two_node_closed(rho, side):
    rho = positive_ratio(rho)
    side = endpoint_side(side)
    if side == 1:
        s2 = 4*(rho+2)/rho
        log_eta = 2*(rho*math.log(2)-math.log(rho+1))/(rho+1)
    else:
        s2 = 4*(2*rho+1)/rho**2
        log_eta = 2*(math.log(2)+rho*math.log(rho/(rho+1)))/(rho+1)
    return math.sqrt(s2), math.exp(log_eta)


if __name__ == '__main__':
    import json
    print(json.dumps([endpoint(rho,n,side) for rho,n in
                     [(1,n) for n in range(1,11)]+[(2,2),(2,3),(3,4)]
                     for side in ([1] if n%2 else [-1,1])],indent=2))
