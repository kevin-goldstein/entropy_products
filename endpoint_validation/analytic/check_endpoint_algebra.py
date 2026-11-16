"""Independent exact-rational checks of the endpoint algebra.
No external packages or floating point calculations are used.

Analytic reduction: u=F'/F, u'=K^2-u^2=-F^-2.
Thus the metric equation is a polynomial in u; the scalar equation
reduces to q=alpha*p/2 and alpha*q+2*p=2. The constraint reduces
to 4*p*(u^2-K^2)=4*p/F^2.
"""
from fractions import Fraction as F

for alpha in [F(1),F(3,2),F(2),F(3),F(5)]:
    L=4+alpha**2;p=4/L;q=2*alpha/L
    assert p*p+q*q == p
    assert alpha*q+2*p == 2
    for a in [F(0),F(1,3),F(-2,5)]:
        K2=L/16-a*a*L*L/(4*alpha*alpha)
        # coefficients of 1,u,u^2 in h''/h+phi'^2-1/4
        assert a*a*(1+4/(alpha*alpha))+p*K2-F(1,4) == 0
        assert 2*a*p-4*a*q/alpha == 0
        assert p*p-p+q*q == 0
        # scalar equation and potential normalization
        assert q == alpha*p/2
        # constant and u^2 in constraint minus 4p(u^2-K^2)
        assert 4*a*a*(1+4/(alpha*alpha))-1+4*p*K2 == 0
        assert 4*(p*p+q*q)-4*p == 0
    for beta in [F(-10),F(-5),F(-3)]:
        rho=2*alpha*(alpha-beta)/L
        if rho<=2:continue
        H=F(7,3)
        ur=-H/(rho*rho-1)
        vr=H*(2*alpha*beta-L)/(4*alpha*(rho*rho-1))
        assert ur*(rho-1+2*p)-2*q*vr == 0
        assert vr*rho*(rho-1)-q*(alpha*vr-2*ur)-beta*H/2 == 0
        assert 2*(rho+1)*(p*ur-q*vr)-H == 0
    # Physical amplitude ratios from h~A*x^p
    assert p*p/(p*p+q*q) == p
    assert -q/p == -alpha/2
    assert (1-p)/p == alpha*alpha/4
    # Critical area-radius metric: m=p/(1-p), Bmetric=1/(1-p)
    m=p/(1-p);Bmetric=1/(1-p)
    Ricci=2*(Bmetric**2-m*m-m-1)/(Bmetric**2)
    assert Ricci == 2*p*(1-p)
    Kretschmann=4*((m*(m-1))**2+2*m*m+(Bmetric**2-1)**2)/(Bmetric**4)
    assert Kretschmann == 4*p*p*(7-12*p+7*p*p)

# Horizon Kretschmann from orthonormal Riemann components:
# f''=-2/B^2+4V/B^4; f'b'/b=(B^2-V)/B^4.
for B in [F(1),F(2),F(3,2)]:
    for V in [F(1,3),F(2),F(7)]:
        f2=-2/B**2+4*V/B**4
        fpbp=(B**2-V)/B**4
        K=f2*f2+4*fpbp*fpbp+4/B**4
        assert K == 12/B**4-24*V/B**6+20*V*V/B**8
print('PASS: exact envelope, constraint, rho forcing, physical ratios, critical area curvature, horizon Kretschmann.')
print('Analytic identities are documented in the accompanying endpoint_algebra_notes.txt.')
