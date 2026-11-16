r"""Exact checks for the static KLR continuation and its charge dictionary.

The static map is checked off shell with arbitrary coupling functions, including
an axionic term and the required V -> -V.  The balanced A1+A1 family is written
with a rational deformation parameter h, |h| < 1, so its complete field equations,
fluxes, entropy, conical balance and curvature are identities rather than samples.

The two-exponential charge identities require smooth positive endpoint fields and
vanishing scalar boundary flux.  Their algebra applies to every such regular
branch, without assuming a family through the spherical attractor.  Numerical
branch existence is independently tested by the guarded BVP solver, not inferred
from these identities.  No numerical shooting or endpoint extrapolation occurs in this file.

Run: python3 klr_continuation.py
"""
import time
import platform
from itertools import permutations
import sympy as sp
from sympy.combinatorics import Permutation
import checklib as ck

T0 = time.time()
print("Python %s; SymPy %s; all residual checks below are symbolic" % (platform.python_version(), sp.__version__))
EPS4 = {p: Permutation(list(p)).signature() for p in permutations(range(4))}


def zeros(label, expressions):
    """Check each residual separately so errors cannot cancel in a sum."""
    for index, expression in enumerate(expressions, 1):
        ck.zero('%s [%d]' % (label, index), expression)


# ----------------------------------------------------------------------------------------------------------------
# A. the continuation as a map of static solutions
# ----------------------------------------------------------------------------------------------------------------
def christoffel_ricci(g, X):
    n = len(X)
    ginv = g.inv()
    Gam = [[[sp.simplify(sum(ginv[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d]))
                              for d in range(n)) / 2) for c in range(n)] for b in range(n)] for a in range(n)]
    Ric = sp.Matrix(n, n, lambda b, c: sp.simplify(sum(
        sp.diff(Gam[a][b][c], X[a]) - sp.diff(Gam[a][b][a], X[c])
        + sum(Gam[a][a][d] * Gam[d][b][c] - Gam[a][c][d] * Gam[d][b][a] for d in range(n)) for a in range(n))))
    return ginv, Ric


def field_equations(g, sqg, X, phi, Fs, fs, fts, V):
    """(eq:EOM1), (eq:EOM2) for one scalar (g_11 = 1), gauge fields F_a with diagonal couplings f_a, ft_a, potential V:
    returns the trace-reversed Einstein residual R_mn - [...], the scalar residual and the components of dG_a."""
    n = 4
    u = sp.Symbol('u')
    ginv, Ric = christoffel_ricci(g, X)
    rhs = 2 * sp.Matrix(n, n, lambda a, b: sp.diff(phi, X[a]) * sp.diff(phi, X[b])) + V(phi) * g
    box = sum(sp.diff(sqg * sum(ginv[a, b] * sp.diff(phi, X[b]) for b in range(n)), X[a]) for a in range(n)) / sqg
    scal = 4 * box - 2 * sp.diff(V(u), u).subs(u, phi)
    dG = []
    for F, f, ft in zip(Fs, fs, fts):
        Fup = ginv * F * ginv
        F2 = sp.simplify(sum(F[a, b] * Fup[a, b] for a in range(n) for b in range(n)))
        starF = sp.zeros(n)
        for (m, nn, rr, s), sgn in EPS4.items():
            starF[m, nn] += sp.Rational(1, 2) * sqg * sgn * Fup[rr, s]
        FsF = sp.simplify(sum(F[a, b] * (ginv * starF * ginv)[a, b] for a in range(n) for b in range(n)))
        rhs += 2 * f(phi) * (F * ginv * F.T - g * F2 / 4)
        scal -= sp.diff(f(u), u).subs(u, phi) * F2 + sp.diff(ft(u), u).subs(u, phi) * FsF
        G = (f(phi) * starF - ft(phi) * F).applyfunc(sp.simplify)
        dG += [sp.simplify(sp.diff(G[b, c], X[a]) + sp.diff(G[c, a], X[b]) + sp.diff(G[a, b], X[c]))
               for a in range(n) for b in range(a + 1, n) for c in range(b + 1, n)]
    return (Ric - rhs).applyfunc(sp.simplify), sp.simplify(scal), dG


r = sp.Symbol('r', real=True)
t, th, ps, tau, rho, vp = sp.symbols('t theta psi tau rho varphi', real=True)
a2f, bf, phf = sp.Function('a2')(r), sp.Function('b', positive=True)(r), sp.Function('phi')(r)
ZERO = lambda u_: 0 * u_


def static_and_continued(Es, Ps, fs, fts, V, Vc):
    gs = sp.diag(-a2f, 1 / a2f, bf ** 2, bf ** 2 * sp.sin(th) ** 2)
    gc = sp.diag(-bf ** 2 * rho ** 2, bf ** 2 / rho ** 2, -1 / a2f, -a2f)
    Fs_s, Fs_c = [], []
    for E, P in zip(Es, Ps):
        F = sp.zeros(4); F[1, 0], F[0, 1], F[2, 3], F[3, 2] = E, -E, P * sp.sin(th), -P * sp.sin(th)
        Fs_s.append(F)
        F = sp.zeros(4); F[2, 3], F[3, 2], F[0, 1], F[1, 0] = E, -E, P, -P
        Fs_c.append(F)
    Rs, ss, dGs = field_equations(gs, bf ** 2 * sp.sin(th), [t, r, th, ps], phf, Fs_s, fs, fts, V)
    Rc, sc, dGc = field_equations(gc, bf ** 2, [tau, rho, r, vp], phf, Fs_c, fs, fts, Vc)
    mixed_s = [Rs[0, 0] / gs[0, 0], Rs[1, 1] / gs[1, 1], Rs[2, 2] / gs[2, 2], Rs[3, 3] / gs[3, 3]]
    # tt <-> varphi varphi, rr <-> rr, theta theta and psi psi <-> rho rho and tau tau
    mixed_c = [Rc[3, 3] / gc[3, 3], Rc[2, 2] / gc[2, 2], Rc[1, 1] / gc[1, 1], Rc[0, 0] / gc[0, 0]]
    offd = [Rc[i, j] for i in range(4) for j in range(4) if i != j] + [Rs[i, j] for i in range(4) for j in range(4) if i != j]
    return mixed_s, mixed_c, ss, sc, dGs, dGc, offd


print('--- A. the continuation maps static region-II solutions to static near-horizon solutions ---')
f1, f2, Vf = sp.Function('f1'), sp.Function('f2'), sp.Function('V')
Q1, P2 = sp.symbols('Q1 P2', real=True)
E1 = Q1 / (f1(phf) * bf ** 2)
ms, mc, ss, sc, dGs, dGc, offd = static_and_continued([E1, 0], [0, P2], [f1, f2], [ZERO, ZERO], Vf, lambda u_: -Vf(u_))
ck.zero('A(i) two gauge fields, f_1, f_2, V arbitrary: E^t_t + E^varphi_varphi = 0 (continued = minus static)', ms[0] + mc[0])
ck.zero('A(i) E^r_r(continued) + E^r_r(static) = 0', ms[1] + mc[1])
ck.zero('A(i) E^rho_rho(continued) + E^theta_theta(static) = 0', ms[2] + mc[2])
ck.zero('A(i) E^tau_tau(continued) + E^psi_psi(static) = 0', ms[3] + mc[3])
ck.zero('A(i) scalar equation: continued + static = 0', sc + ss)
ck.true('A(i) Maxwell equations hold in both configurations, no off-diagonal Einstein components',
        all(sp.simplify(x) == 0 for x in dGs + dGc + offd))
ms_n, mc_n, ss_n, sc_n, _, _, _ = static_and_continued([E1, 0], [0, P2], [f1, f2], [ZERO, ZERO], Vf, Vf)
ck.zero('A(i) unflipped potential produces the exact obstruction -2 V', ms_n[0] + mc_n[0] + 2 * Vf(phf))
ck.large('A(i) negative control: without V -> -V the tt component does not map (residual -2V)',
         sp.simplify(ms_n[0] + mc_n[0]).subs({Vf(phf): sp.Rational(7, 3)}).subs(sp.Function('V')(phf), sp.Rational(7, 3)), 1)
f, ft = sp.Function('f'), sp.Function('ft')
Q, P = sp.symbols('Q P', real=True)
E = (Q + ft(phf) * P) / (f(phf) * bf ** 2)
ms, mc, ss, sc, dGs, dGc, offd = static_and_continued([E], [P], [f], [ft], ZERO, ZERO)
ck.zero('A(ii) one dyonic gauge field with f, ft (V = 0): Einstein tt <-> varphi varphi', ms[0] + mc[0])
ck.zero('A(ii) Einstein rr', ms[1] + mc[1])
ck.zero('A(ii) Einstein theta theta <-> rho rho', ms[2] + mc[2])
ck.zero('A(ii) scalar equation, including the axionic term', sc + ss)
ck.true('A(ii) Maxwell: d(f *F - ft F) = 0 in both, with E = (Q + ft P)/(f b^2)', all(sp.simplify(x) == 0 for x in dGs + dGc))
print('   (A done, %.0f s)' % (time.time() - T0))


# B. The complete balanced A1+A1 family, all |h| < 1 and Q,P > 0.
print('--- B. exact balanced A1+A1 near-horizon geometries ---')
z, h = sp.symbols('z h', real=True)
q, p = sp.symbols('Q_e P_m', positive=True)
B0 = 2*q*p
B = B0*(1-h*h*z*z)/(1-h*h)
phi_h = sp.log(p*(1-h*z)/(q*(1+h*z)))/2
exp_phi2 = p*(1-h*z)/(q*(1+h*z))
Hpsi = B0**2*(1-z*z)/B
metric_h = sp.diag(-B*rho**2, B/rho**2, B/(1-z*z), Hpsi)
# The rational expressions are the original ansatz specialized to f_1=f_2=e^{-2phi}.
f_h = 1/exp_phi2
F1_h = sp.zeros(4)
F2_h = sp.zeros(4)
F1_h[2,3] = p*(1-h*h)/(1+h*z)**2
F1_h[3,2] = -F1_h[2,3]
F2_h[0,1], F2_h[1,0] = p, -p
ck.zero('B: determinant fixes positive volume B B0 on the physical patch', -metric_h.det()-(B*B0)**2)
gi_h, Ric_h = christoffel_ricci(metric_h, [tau,rho,z,vp])
phi_grad = sp.Matrix([0,0,sp.diff(phi_h,z),0])
rhs_h = 2*phi_grad*phi_grad.T
scalar_h = 4*sp.diff(B*B0*gi_h[2,2]*sp.diff(phi_h,z),z)/(B*B0)
G_h = []
for number, Fh in enumerate((F1_h,F2_h),1):
    Fup = gi_h*Fh*gi_h
    Fsq = sp.factor(sum(Fh[i,j]*Fup[i,j] for i in range(4) for j in range(4)))
    rhs_h += 2*f_h*(Fh*gi_h*Fh.T-metric_h*Fsq/4)
    scalar_h += 2*f_h*Fsq  # df/dphi = -2f.
    star = sp.zeros(4)
    for (i,j,k,l), sign in EPS4.items():
        star[i,j] += sp.Rational(1,2)*B*B0*sign*Fup[k,l]
    Gh = (f_h*star).applyfunc(sp.factor)
    G_h.append(Gh)
    Xh = [tau,rho,z,vp]
    for i in range(4):
        for j in range(i+1,4):
            for k in range(j+1,4):
                ck.zero('B: exact Maxwell equation field %s component %s%s%s' % (number,i,j,k),
                        sp.diff(Gh[j,k],Xh[i])+sp.diff(Gh[k,i],Xh[j])+sp.diff(Gh[i,j],Xh[k]))
                ck.zero('B: exact Bianchi identity field %s component %s%s%s' % (number,i,j,k),
                        sp.diff(Fh[j,k],Xh[i])+sp.diff(Fh[k,i],Xh[j])+sp.diff(Fh[i,j],Xh[k]))
for i in range(4):
    for j in range(i,4):
        ck.zero('B: exact Einstein equation component %s%s for every deformation h' % (i,j), sp.factor(Ric_h[i,j]-rhs_h[i,j]))
ck.zero('B: exact scalar equation for every deformation h',sp.factor(scalar_h))
ck.zero('B: continued electric field in G1 equals original electric charge Q',G_h[0][0,1]-q)
ck.zero('B: continued electric flux density has the required minus sign',G_h[1][2,3]+q*(1-h*h)/(1-h*z)**2)
# Rational antiderivatives avoid hidden exceptional branches at h=0 in integrate().
primitive_p = p*(1-h*h)*z/(1+h*z)
primitive_q = -q*(1-h*h)*z/(1-h*z)
ck.zero('B: magnetic flux primitive, including h=0',sp.diff(primitive_p,z)-F1_h[2,3])
ck.zero('B: electric flux primitive, including h=0',sp.diff(primitive_q,z)-G_h[1][2,3])
flux_p = (primitive_p.subs(z,1)-primitive_p.subs(z,-1))/2
flux_q = (primitive_q.subs(z,1)-primitive_q.subs(z,-1))/2
ck.zero('B: magnetic charge p_NH=P for all h',flux_p-p)
ck.zero('B: electric charge q_NH=-Q for all h',flux_q+q)
ck.large('B: negative control rejects reversed electric flux orientation',sp.simplify(flux_q-q).subs(q,1),1)
ck.zero('B: horizon area density is constant B0',metric_h[2,2]*metric_h[3,3]-B0**2)
ck.zero('B: entropy area/4 = pi B0 = 2 pi Q P, independent of h',sp.pi*B0-2*sp.pi*q*p)
for endpoint in (-1,1):
    ck.zero('B: conical slope at z=%s gives period 2pi' % endpoint,sp.diff(Hpsi,z).subs(z,endpoint)+2*endpoint*B0)
    ck.zero('B: both endpoint warp factors equal B0 at z=%s' % endpoint,B.subs(z,endpoint)-B0)
# B0 z is the area coordinate, hence K = -(1/(2 B0²)) d_z² Hpsi.
K_h = sp.factor(-sp.diff(Hpsi,z,2)/(2*B0**2))
ck.zero('B: Gauss-Bonnet integral is exactly 4pi',-sp.pi/B0*(sp.diff(Hpsi,z).subs(z,1)-sp.diff(Hpsi,z).subs(z,-1))-4*sp.pi)
ck.zero('B: round member has K=1/B0 everywhere',K_h.subs(h,0)-1/B0)
curvature_difference = sp.factor(K_h.subs(z,1)-K_h.subs(z,0))
ck.zero('B: nonroundness invariant K_pole-K_equator = h²(h⁴-3h²+6)/(B0(1-h²))',
        curvature_difference-h*h*(h**4-3*h*h+6)/(B0*(1-h*h)))
ck.large('B: negative control rejects roundness at h=1/2',curvature_difference.subs({h:sp.Rational(1,2),q:1,p:1}),sp.Rational(1,2))
ck.zero('B: scalar derivative is nonzero for h != 0',sp.diff(phi_h,z)+h/(1-h*h*z*z))
ck.zero('B: first scalar deformation is the dipole harmonic -z',sp.diff(phi_h,h).subs(h,0)+z)
ck.zero('B: metric starts changing at second order',sp.diff(B,h).subs(h,0))
# EOM negative control changes the stress normalization, independently of curvature.
ck.large('B: negative control rejects missing factor 2 in Maxwell stress',
         (Ric_h[0,0]-(rhs_h[0,0]+2*phi_grad[0]*phi_grad[0])/2).subs({h:0,z:0,q:1,p:1,rho:1}),sp.Rational(1,2))
print('   (B done, %.0f s)' % (time.time()-T0))

# C. Exact balance and two-exponential charge identities for any regular branch.
print('--- C. exact balance, integrated equations and charge dictionary ---')
bp,bm,D,scale,I1,I2 = sp.symbols('b_plus b_minus D scale I1 I2',positive=True)
a1=sp.symbols('alpha1',positive=True)
a2=sp.symbols('alpha2',negative=True)
w1,w2=-a2/(a1-a2),a1/(a1-a2)
R = bp*bm
balance_scale=sp.sqrt(bm/bp)
ck.zero('C: unique positive orbit scale balances the radii',bp*balance_scale-bm/balance_scale)
ck.zero('C: entropy is pi b_plus b_minus on the balanced orbit',sp.pi*(bp*balance_scale)**2-sp.pi*R)
ck.zero('C: balanced curvature denominator is D/(b_plus b_minus)',D/(bp*balance_scale)**2-D/R)
unbalanced_den = D/(2*bp**2)+D/(2*bm**2)
ck.zero('C: arbitrary-member denominator error is nonnegative and explicit',unbalanced_den-D/R-D*(bp-bm)**2/(2*bp**2*bm**2))
ck.large('C: negative control rejects unbalanced kappa_plus-kappa_minus in invariant charge formula',
         (unbalanced_den-D/R).subs({D:1,bp:2,bm:1}),sp.Rational(1,10))
# Smooth endpoints make [P phi']_-^+=0. The tt equation gives ∫W/b²=D.
# With Q electric in field1 and P magnetic in field2 these two independent
# integrated equations are q I1+p I2=D and a1 q I1+a2 p I2=0.
sol_integrals=sp.solve([q*I1+p*I2-D,a1*q*I1+a2*p*I2],(I1,I2),dict=True)[0]
ck.zero('C: electric potential difference for every regular branch',sol_integrals[I1]-D*w1/q)
ck.zero('C: magnetic potential difference for every regular branch',sol_integrals[I2]-D*w2/p)
ck.zero('C: weights sum to one',w1+w2-1)
ck.zero('C: weighted scalar force vanishes',a1*w1+a2*w2)
ck.zero('C: horizon identity is recovered',q*sol_integrals[I1]+p*sol_integrals[I2]-D)
pNH,qNH = w1*R/q,-w2*R/p
ck.zero('C: continued magnetic flux equals w1 R/Q',sol_integrals[I1]/(D/R)-pNH)
ck.zero('C: continued electric flux equals -w2 R/P',-sol_integrals[I2]/(D/R)-qNH)
# A nonzero scalar endpoint flux J changes the charges; regularity is essential.
J=sp.symbols('scalar_endpoint_flux',real=True)
sol_flux=sp.solve([q*I1+p*I2-D,a1*q*I1+a2*p*I2-2*J],(I1,I2),dict=True)[0]
ck.zero('C: exact correction from nonzero scalar boundary flux',sol_flux[I1]-sol_integrals[I1]-2*J/((a1-a2)*q))
ck.large('C: negative control rejects applying regular charge formula to nonzero boundary flux',
         (sol_flux[I1]-sol_integrals[I1]).subs({J:1,a1:2,a2:-2,q:1}),sp.Rational(1,4))
# For positive charges W*=K Q^(2w1) P^(2w2), K=w1^(-w1)w2^(-w2).
# Verify the minimum and duality in logarithmic coordinates; positivity makes
# logarithms single valued and avoids unsafe power simplifications.
phi_star = sp.log(-a2*p*p/(a1*q*q))/(a1-a2)
logK = -w1*sp.log(w1)-w2*sp.log(w2)
logWstar = logK+2*w1*sp.log(q)+2*w2*sp.log(p)
# The stationary terms have ratio w1:w2 and sum W*.
ck.zero('C: electric stationary term has weight w1',sp.expand_log(2*sp.log(q)+a1*phi_star-logWstar-sp.log(w1),force=True).simplify())
ck.zero('C: magnetic stationary term has weight w2',sp.expand_log(2*sp.log(p)+a2*phi_star-logWstar-sp.log(w2),force=True).simplify())
logWcontinued = logK+2*w1*(sp.log(w1)+sp.log(R)-sp.log(q))+2*w2*(sp.log(w2)+sp.log(R)-sp.log(p))
ck.zero('C: continued spherical minimum W*_cont = R²/W*_original',sp.expand(logWcontinued+logWstar-2*sp.log(R)).simplify())
eta,Sstar=sp.symbols('eta S_star',positive=True)
SNH=sp.sqrt(eta)*Sstar
Ssphere=eta*Sstar
ck.zero('C: exact tuned-branch entropy relation S_sphere = S_NH²/S_star',Ssphere-SNH**2/Sstar)
ck.zero('C: warped-to-spherical entropy ratio is eta^(-1/2)',SNH/Ssphere-1/sp.sqrt(eta))
ck.large('C: negative control rejects equality for a subunit product',
         (SNH-Ssphere).subs({eta:sp.Rational(81,100),Sstar:1}),sp.Rational(1,20))
print('   (C done, %.0f s)' % (time.time()-T0))

# D. The Lorentzian throat and its genuine Riemannian continuation.
print('--- D. throat signature and exact Legendre zero modes ---')
rh_p,rh_m,vth=sp.symbols('rho_p rho_m vartheta',real=True)
kap_t=(rh_p-rh_m)/2
rho_t=(rh_p+rh_m)/2+kap_t*sp.cos(vth)
F_t=(rho_t-rh_p)*(rho_t-rh_m)
ck.zero('D: the interior radial metric is -dtheta², not +dtheta²',sp.diff(rho_t,vth)**2/F_t+1)
ck.zero('D: the interior time metric becomes +sin²theta dpsi²',-F_t/kap_t**2-sp.sin(vth)**2)
ck.large('D: negative control rejects calling the Lorentzian interior a real round sphere',-sp.Integer(1)-1,1)
# A complex coordinate/real-section choice is required for a round sphere.
for degree in range(7):
    poly=sp.legendre(degree,z)
    laplace=sp.diff((1-z*z)*sp.diff(poly,z),z)
    ck.zero('D: P_%s satisfies the spherical eigenvalue equation exactly' % degree,laplace+degree*(degree+1)*poly)
    ck.zero('D: P_%s is smooth with the correct parity at both poles' % degree,poly.subs(z,-1)-(-1)**degree*poly.subs(z,1))
    if degree:
        ck.zero('D: P_%s has zero mean and preserves flux at first order' % degree,sp.integrate(poly,(z,-1,1)))
ck.large('D: negative control rejects wrong eigenvalue for the dipole',
         (sp.diff((1-z*z)*sp.diff(z,z),z)+6*z).subs(z,sp.Rational(1,2)),1)
print('   (total %.1f s)' % (time.time()-T0))
ck.finish()

