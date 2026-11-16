#!/usr/bin/env python3
"""Supplemental Material figures for the interior motion in the (U, phi) plane.

Writes uphi_tuning.pdf and uphi_reflections.pdf (Supplement figures sm:fig-tuning and sm:fig-reflections)
and uphi_figures_metadata.json, which records every number quoted in their captions, to
results/uphi_figures/ by default (choose another directory with --output-dir).

The interior of a black hole with two horizons is the motion of a particle, cf. the autonomous system of the
Supplemental Material with d r / d tau = R and U = (1/2) log(-a^2):

    U'' = -W,   phi'' = -(1/2) dW/dphi,   U'^2 + phi'^2 + W = Delta^2,
    W = Q_1^2 e^{2U + alpha_1 phi} + Q_2^2 e^{2U + alpha_2 phi}.

The particle enters from the outer horizon with velocity (Delta, 0) at phi = phi_+ = phi_0 + epsilon and leaves
with U = -v tau + O(1), phi = w tau + O(1).  The inner horizon is regular when w = 0.

Units: Delta = 1, i.e. the plotted coordinate is U - log Delta, and U = tau Delta on the incoming asymptote.
The script integrates the equations itself (about twenty seconds); it needs numpy, scipy and matplotlib only.
Reference values quoted in the Supplemental Material are asserted below.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

_cache = tempfile.TemporaryDirectory(prefix="hot-attractors-uphi-")
os.environ.setdefault("MPLCONFIGDIR", _cache.name)
os.environ.setdefault("XDG_CACHE_HOME", _cache.name)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Arc
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from figure_scripts.figure_style import apply as apply_style

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "uphi_figures",
                     help="directory for the two PDFs and the metadata (default: results/uphi_figures)")
_args = _parser.parse_args()
OUT = _args.output_dir.resolve()
if OUT == HERE or HERE in OUT.parents:
    raise SystemExit("Choose an output directory outside the uphi_figures source tree")
OUT.mkdir(parents=True, exist_ok=True)
FIG = DATA = OUT


# ----------------------------------------------------------------------------------------------- dynamics
class Model:
    def __init__(self, a1, a2, q1, q2):
        """Couplings a1 > 0 > a2 and squared charges q1 = Q_1^2, q2 = Q_2^2."""
        self.a1, self.a2, self.q1, self.q2 = float(a1), float(a2), float(q1), float(q2)
        self.phi0 = np.log(-self.a2*self.q2/(self.a1*self.q1))/(self.a1 - self.a2)   # attractor value
        self.V0 = self.V(self.phi0)
        self.nu = (-1 + np.sqrt(1 - 2*self.a1*self.a2))/2                             # nu(nu+1) = -a1 a2/2
        self.kappa = (np.hypot(2, self.a1), np.hypot(2, self.a2))
        self.beta = (np.arctan(2/abs(self.a1)), np.arctan(2/abs(self.a2)))            # wall angles to the U axis
        self.normal = (np.array([2, self.a1])/self.kappa[0], np.array([2, self.a2])/self.kappa[1])

    def V(self, phi):
        return self.q1*np.exp(self.a1*phi) + self.q2*np.exp(self.a2*phi)

    def W(self, U, phi):
        return np.exp(2*U)*self.V(phi)

    def rhs(self, t, y):
        U, phi, Ud, phid = y
        W1 = self.q1*np.exp(2*U + self.a1*phi)
        W2 = self.q2*np.exp(2*U + self.a2*phi)
        return [Ud, phid, -(W1 + W2), -0.5*(self.a1*W1 + self.a2*W2)]


def symmetric(nu):
    """Symmetric model alpha_1 = -alpha_2 with unit charges."""
    a = np.sqrt(2*nu*(nu + 1))
    return Model(a, -a, 1.0, 1.0)


def ratio(nu, zeta):
    """Couplings (s, -zeta s) at index nu with charges (Q_1^2, Q_2^2) = (zeta, 1), so that phi_0 = 0."""
    s = np.sqrt(2*nu*(nu + 1)/zeta)
    return Model(s, -zeta*s, zeta, 1.0)


def shoot(m, eps, pad=14.0, rtol=1e-12, atol=1e-14, dense=False):
    """Integrate from the outer horizon asymptote to the free exit; return the exit data."""
    php = m.phi0 + eps
    U0 = min(-m.a1*php/2, -m.a2*php/2) - 0.5*np.log(max(m.q1, m.q2)) - pad     # both exponentials < e^{-2 pad}
    T = 2*abs(U0) + 60.0
    sol = solve_ivp(m.rhs, (U0, U0 + T), [U0, php, 1.0, 0.0], method="DOP853", rtol=rtol, atol=atol,
                    dense_output=dense)
    U, phi, Ud, phid = sol.y[:, -1]
    x = sol.y[1] - m.phi0
    out = dict(v=-Ud, w=phid, phi_out=phi, W_end=m.W(U, phi),
               nodes=int(np.sum(np.sign(x[:-1])*np.sign(x[1:]) < 0)),
               energy_err=abs(Ud**2 + phid**2 + m.W(U, phi) - 1), sol=sol)
    out["u1"] = U + sol.t[-1]                      # exit asymptote U = -tau + u1 when w = 0 (u0 = 0 here)
    out["eta"] = 16*np.exp(-2*out["u1"])/m.V0**2   # b_+ b_- = 4 Delta^2 e^{-(u0+u1)}; meaningful for w = 0
    return out


def path(m, eps, umin, npts=12000):
    """Points (U, phi) of the trajectory, restricted to U > umin."""
    o = shoot(m, eps, dense=True)
    s = o["sol"]
    t = np.linspace(s.t[0], s.t[-1], npts)
    U, phi = s.sol(t)[:2]
    keep = U > umin
    i0, i1 = np.argmax(keep), len(keep) - np.argmax(keep[::-1])
    return U[i0:i1], phi[i0:i1], o


# ----------------------------------------------------------------------------------------------- style
# LaTeX typography when available, Computer Modern mathtext otherwise (figure_scripts/figure_style.py).
apply_style(9, **{"axes.labelsize": 10,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
})
BLUE = "#1f5f95"       # regular solutions
ORANGE = "#c46800"     # singular paths; mirrors
INK, INK2, MUTE = "#0b0b0b", "#52514e", "#8a8983"
WALL, EDGE = "#eeede9", "#a3a29b"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]      # one hue, light to dark: increasing epsilon
SMALL = 8


def place(fig, left, bottom, width, height):
    """Axes from a box in inches."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left/W, bottom/H, width/W, height/H])


def frame(ax, xl, yl, title):
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal", adjustable="box")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=9, loc="left", pad=6)


def forbidden(ax, m, yl):
    """Shade W > Delta^2, the region the particle cannot enter."""
    ph = np.linspace(yl[0] - 1, yl[1] + 1, 3000)
    Uz = -0.5*np.log(m.V(ph))
    ax.fill_betweenx(ph, Uz, 50, color=WALL, lw=0, zorder=1)
    ax.plot(Uz, ph, color=EDGE, lw=.8, zorder=2)


def arrow(ax, p0, p1, color, size=8, z=8):
    ax.annotate("", xy=p1, xytext=p0, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0, mutation_scale=size, shrinkA=0, shrinkB=0))


def arrow_on(ax, U, phi, at, leg, color, size=8, z=8):
    """Arrowhead on the incoming ('in') or outgoing ('out') leg where U = at."""
    im = int(np.argmax(U))
    i = int(np.argmin(abs(U[:im] - at))) if leg == "in" else im + int(np.argmin(abs(U[im:] - at)))
    j = min(i + 12, len(U) - 1)
    arrow(ax, (U[i], phi[i]), (U[j], phi[j]), color, size, z)


META = {}

# =============================================================================== Figure: tuning epsilon
ex = Model(np.sqrt(7), -2*np.sqrt(7), 2.0, 1.0)            # the excess example of the Letter
eps_reg = brentq(lambda e: shoot(ex, e)["w"], 0.3, 0.6, xtol=1e-14, rtol=1e-14)
o_reg = shoot(ex, eps_reg)
assert o_reg["nodes"] == 2 and abs(o_reg["w"]) < 1e-12
assert abs(eps_reg - 0.44279366227) < 1e-9 and abs(o_reg["eta"] - 1.02205318802) < 1e-8     # quoted values
EPS_SING = (0.2, 1.0)
META["tuning"] = dict(alpha=[ex.a1, ex.a2], Qsq=[ex.q1, ex.q2], nu=ex.nu, eps_regular=eps_reg, eta=o_reg["eta"],
                      w_singular={str(e): shoot(ex, e)["w"] for e in EPS_SING})

ZETA = 2.0
NU_INF_PLUS = (np.sqrt(33) - 1)/2                           # two node endpoint, epsilon -> +infinity
NUS = [1.9, 2.0, 2.1, ex.nu, 2.3, NU_INF_PLUS]
grid = np.concatenate([-np.geomspace(1.75, 0.004, 70), [0.0], np.geomspace(0.004, 2.75, 90)])
curves, zeros = [], []
for nu in NUS:
    m = ratio(nu, ZETA)
    w = np.array([0.0 if e == 0 else shoot(m, e, rtol=1e-10, atol=1e-12)["w"] for e in grid])
    brackets = [(grid[i], grid[i + 1]) for i in range(len(grid) - 1)
                if w[i]*w[i + 1] < 0 and grid[i]*grid[i + 1] > 0]
    zeros.append([brentq(lambda e: shoot(m, e)["w"], a, b, xtol=1e-13, rtol=1e-13) for a, b in brackets])
    assert all(shoot(m, z)["nodes"] == 2 for z in zeros[-1])                 # the branch with two nodes
    curves.append(w)
    b1, b2 = m.beta
    assert abs(shoot(m, 8.0)["w"] - np.sin(4*b1 + 2*b2 - np.pi)) < 1e-6      # separated reflection value
META["tuning"]["family"] = dict(zeta=ZETA, nu=NUS, zeros=zeros,
                                plateau=[float(np.sin(4*ratio(nu, ZETA).beta[0] + 2*ratio(nu, ZETA).beta[1] - np.pi))
                                         for nu in NUS])
assert abs(zeros[3][0] - eps_reg) < 1e-10

fig = plt.figure(figsize=(6.8, 2.5))
xl, yl = (-6.9, 0.3), (-1.0, 2.45)
h = 1.78
ax = place(fig, .50, .45, h*(xl[1] - xl[0])/(yl[1] - yl[0]), h)
frame(ax, xl, yl, "(a) Paths at fixed coupling")
forbidden(ax, ex, yl)
for e in EPS_SING:
    U, phi, o = path(ex, e, xl[0] - .5)
    ax.plot(U, phi, color=ORANGE, lw=1.1, zorder=4)
    arrow_on(ax, U, phi, -4.2, "in", ORANGE)
    arrow_on(ax, U, phi, -5.0, "out", ORANGE)
U, phi, o = path(ex, eps_reg, xl[0] - .5)
ax.plot(U, phi, color=BLUE, lw=1.9, zorder=5, solid_capstyle="round")
arrow_on(ax, U, phi, -6.0, "in", BLUE, 9)
arrow_on(ax, U, phi, -5.25, "out", BLUE, 9)
im = int(np.argmax(U))
ax.plot([U[im]], [phi[im]], "o", ms=4.5, mfc="white", mec=BLUE, mew=1.2, zorder=9)
ax.text(U[im] + .16, phi[im] - .04, "at rest", fontsize=SMALL, color=INK2, va="top", ha="left")
ax.text(-6.75, 1.93, r"$\epsilon=1$:  $w>0$", fontsize=SMALL, color=INK, va="bottom")
ax.text(-6.75, .56, r"$\epsilon=%.4f$:  $w=0$" % eps_reg, fontsize=SMALL, color=INK, va="bottom")
ax.text(-6.75, -.2, r"$\epsilon=0.2$:  $w<0$", fontsize=SMALL, color=INK, va="top")
ax.set_xlabel(r"$U-\log\Delta$")
ax.set_ylabel(r"$\phi-\phi_0$")
ax.set_xticks(range(-6, 1, 2))
ax.set_yticks([0, 1, 2])

bx = place(fig, 4.72, .45, 1.62, h)
bx.axhline(0, color=INK2, lw=.6, zorder=2)
for k, (nu, w) in enumerate(zip(NUS, curves)):
    main = k == 3
    bx.plot(grid, w, color=BLUE if main else MUTE, lw=1.7 if main else .8, zorder=5 if main else 3)
    for z in zeros[k]:
        bx.plot([z], [0], "o", ms=5 if main else 3.2, mfc=BLUE if main else MUTE, mec="white", mew=.7,
                zorder=7 if main else 6)
    bx.text(2.83, w[-1], [r"$1.9$", r"$2$", r"$2.1$", r"$2.19$", r"$2.3$", r"$2.37$"][k], fontsize=SMALL,
            color=INK if main else INK2, va="center", ha="left", clip_on=False)
bx.text(2.83, .54, r"$\nu$", fontsize=9, color=INK2, va="center", ha="left", clip_on=False)
for e in EPS_SING:
    bx.plot([e], [META["tuning"]["w_singular"][str(e)]], "o", ms=4, mfc=ORANGE, mec="white", mew=.7, zorder=8)
bx.plot([0], [0], "o", ms=4, mfc="white", mec=INK2, mew=.9, zorder=9)
bx.set_xlim(-1.75, 2.75)
bx.set_ylim(-.14, .56)
bx.set_xticks([-1, 0, 1, 2])
bx.set_yticks([0, .2, .4])
bx.spines[["top", "right"]].set_visible(False)
bx.set_xlabel(r"$\epsilon$")
bx.set_ylabel(r"$w/\Delta$", labelpad=2)
bx.set_title("(b) Exit scalar velocity", fontsize=9, loc="left", pad=6)
fig.savefig(FIG / "uphi_tuning.pdf", metadata={
    "Title": "Tuning the horizon scalar in the (U, phi) plane",
    "Subject": "Interior paths of the asymmetric excess example and exit scalar velocity against epsilon",
    "CreationDate": None, "ModDate": None,
})
plt.close(fig)

# ==================================================================== Figure: separated reflections
N = 3
beta = np.pi/(2*N + 2)
alpha_inf = 2/np.tan(beta)
nu_inf = (-1 + np.sqrt(1 + 2*alpha_inf**2))/2
m_inf = symmetric(nu_inf)
kap = m_inf.kappa[0]
p_hat = np.sin((2*np.arange(1, N + 2) - 1)*beta)
eta_inf = 0.25*np.exp(-4*np.sin(beta)*np.sum(p_hat*np.log(p_hat)))
EPS_BRANCH = (0.5, 1.0, 2.0, 4.0)
branch = []
for e in EPS_BRANCH:
    nu = brentq(lambda v: shoot(symmetric(v), e)["w"], 2.94, 3.0, xtol=1e-14, rtol=1e-14)
    o = shoot(symmetric(nu), e)
    assert o["nodes"] == N and abs(o["w"]) < 1e-11 and abs(o["phi_out"] + e) < 1e-8
    branch.append(dict(eps=e, nu=nu, eta=o["eta"]))
assert abs(nu_inf - 2.950631) < 1e-6 and abs(eta_inf - 0.96366977) < 1e-8                    # quoted values
assert abs(branch[-1]["nu"] - 2.9506313195532523) < 1e-10                                    # branch data
META["reflections"] = dict(n=N, beta=beta, alpha_inf=alpha_inf, nu_inf=nu_inf, eta_inf=eta_inf,
                           p_hat=p_hat.tolist(), branch=branch,
                           nu_minus_nu_inf=[b["nu"] - nu_inf for b in branch],
                           eta_minus_eta_inf=[b["eta"] - eta_inf for b in branch])

# straight segments joined at the displaced mirrors, at the endpoint coupling, for the largest epsilon
EPS = EPS_BRANCH[-1]
pos, vel = np.array([-40.0, EPS]), np.array([1.0, 0.0])
corners, hits = [pos.copy()], []
for j in range(N + 1):
    best = None
    for nrm in m_inf.normal:
        pn = nrm @ vel
        if pn <= 1e-12:
            continue
        lam = (np.log(4*pn*pn)/kap - nrm @ pos)/pn          # mirror: n.X = log(4 p^2 / Q^2)/kappa, Q = 1
        if lam > 1e-9 and (best is None or lam < best[0]):
            best = (lam, nrm, pn)
    lam, nrm, pn = best
    pos = pos + lam*vel
    corners.append(pos.copy())
    hits.append((pos.copy(), nrm, pn))
    vel = vel - 2*pn*nrm
corners.append(pos + 60*vel)
corners = np.array(corners)
assert np.allclose(vel, [-1, 0], atol=1e-12) and np.allclose([hh[2] for hh in hits], p_hat, atol=1e-12)
assert abs(corners[-2][1] + EPS) < 1e-12                     # the construction leaves along phi = -epsilon
META["reflections"]["model_exit_velocity"] = vel.tolist()

fig = plt.figure(figsize=(6.8, 2.42))
h = 1.62
# (a) one reflection: the first reflection of the epsilon = 4 path with the second exponential removed
nrm, tng = m_inf.normal[0], np.array([m_inf.a1, -2.0])/kap
p, q = nrm @ np.array([1.0, 0.0]), tng @ np.array([1.0, 0.0])
x_mirror, x_turn = np.log(4*p*p)/kap, np.log(p*p)/kap
M = hits[0][0]
tau = np.linspace(-25, 25, 3001)
x = (np.log(p*p) - 2*np.log(np.cosh(kap*p*tau/2)))/kap       # exact single exponential solution
Xs = np.outer(x, nrm) + np.outer(tng @ M + q*tau, tng)
turn = x_turn*nrm + (tng @ M)*tng
xl, yl = (M[0] - 2.05, M[0] + 1.15), (EPS - 2.5, EPS + .7)
ax = place(fig, .47, .45, h, h)
frame(ax, xl, yl, "(a) One reflection")
Ug, Pg = np.meshgrid(np.linspace(xl[0], xl[1], 300), np.linspace(yl[0], yl[1], 300))
W1 = np.exp(2*Ug + m_inf.a1*Pg)
ax.contourf(Ug, Pg, W1, levels=[1, 1e40], colors=[WALL], zorder=1)
ax.contour(Ug, Pg, W1, levels=[1], colors=[EDGE], linewidths=.8, zorder=2)
ax.contour(Ug, Pg, W1, levels=[p*p], colors=[MUTE], linewidths=.5, zorder=2)
line = np.array([M + s*tng for s in (-6, 6)])
ax.plot(line[:, 0], line[:, 1], color=ORANGE, lw=1.0, ls=(0, (4, 2)), zorder=3)
v_out = np.array([1.0, 0.0]) - 2*p*nrm
for P in (M - 8*np.array([1.0, 0.0]), M + 8*v_out):
    ax.plot([P[0], M[0]], [P[1], M[1]], color=INK2, lw=.7, ls=(0, (1.5, 1.5)), zorder=4)
ax.plot(Xs[:, 0], Xs[:, 1], color=BLUE, lw=1.7, zorder=5)
i = int(np.argmin(abs(Xs[:, 0] - (xl[0] + .75))))
arrow(ax, Xs[i], Xs[i + 12], BLUE, 9)
i0 = int(np.argmax(x))                                     # turning point; the outgoing leg follows
i = i0 + int(np.argmin(abs(Xs[i0:, 0] - (M[0] + .8))))
arrow(ax, Xs[i], Xs[i + 12], BLUE, 9)
ax.plot(*turn, "o", ms=4, color=BLUE, zorder=7)
ax.plot(*M, "o", ms=4.2, mfc="white", mec=ORANGE, mew=1.1, zorder=7)
key = [Line2D([], [], color=EDGE, lw=.8, label=r"$\Delta^2$"),
       Line2D([], [], color=ORANGE, lw=1.0, ls=(0, (4, 2)), label=r"$4p^2$,  mirror"),
       Line2D([], [], color=MUTE, lw=.5, label=r"$p^2$,  turning")]
leg = ax.legend(handles=key, title=r"$Q_a^2e^{\kappa_ax}=$", loc="lower left", bbox_to_anchor=(-.02, -.02),
                frameon=False, fontsize=SMALL, title_fontsize=SMALL, handlelength=1.5, labelspacing=.25,
                borderpad=.2, handletextpad=.5)
leg._legend_box.align = "left"
ax.set_xlabel(r"$U-\log\Delta$")
ax.set_ylabel(r"$\phi-\phi_0$")
ax.set_xticks([-11, -10, -9])
ax.set_yticks([2, 3, 4])

# (b) regular solutions with three nodes along the branch, and the separated reflection construction
xl, yl = (-12.6, 0.45), (-4.75, 4.75)
bx = place(fig, 2.60, .45, h*(xl[1] - xl[0])/(yl[1] - yl[0]), h)
frame(bx, xl, yl, r"(b) Regular solutions, $n=3$")
forbidden(bx, m_inf, yl)
for k, b in enumerate(branch):
    U, phi, o = path(symmetric(b["nu"]), b["eps"], xl[0] - .5)
    bx.plot(U, phi, color=RAMP[k], lw=1.3, zorder=4 + k)
arrow_on(bx, U, phi, -11.3, "in", RAMP[-1], 9, 9)
arrow_on(bx, U, phi, -10.7, "out", RAMP[-1], 9, 9)
bx.plot(corners[:, 0], corners[:, 1], color=ORANGE, lw=.8, ls=(0, (4, 2)), zorder=10)
for j, (P, nrm_j, pn) in enumerate(hits, 1):
    tg = np.array([nrm_j[1], -nrm_j[0]])
    bar = np.array([P + s*tg for s in (-.95, .95)])
    bx.plot(bar[:, 0], bar[:, 1], color=ORANGE, lw=1.5, zorder=10, solid_capstyle="butt")
    Q = P + .5*nrm_j + (1.45 if tg[0] > 0 else -1.45)*tg     # beside the mirror, in the shaded region
    bx.text(Q[0], Q[1], str(j), fontsize=SMALL, color=INK2, ha="center", va="center", zorder=11)
bx.set_xlabel(r"$U-\log\Delta$")
bx.set_ylabel(r"$\phi-\phi_0$", labelpad=-1)
bx.set_xticks([-12, -8, -4, 0])
bx.set_yticks([-4, -2, 0, 2, 4])

# (c) unfolding: reflect the wedge instead of the path (walls idealised as lines through one apex)
R = 1.0
cw = 1.88
xr = (-1.05, 1.05)
yspan = (xr[1] - xr[0])*h/cw
cx = place(fig, 4.895, .45, cw, h)
cx.set_xlim(*xr)
cx.set_ylim(1.13 - yspan, 1.13)
cx.set_aspect("equal")
cx.axis("off")
cx.set_title(r"(c) Unfolding at $\alpha_\infty$", fontsize=9, loc="left", pad=6)
TINT = "#dbe7f5"
for k in range(N + 2):
    th1, th2 = np.degrees(np.pi - (2*k + 1)*beta), np.degrees(np.pi - (2*k - 1)*beta)
    fc = TINT if k in (0, N + 1) else ("#f3f2ee" if k % 2 else "white")
    cx.add_patch(Wedge((0, 0), R, th1, th2, fc=fc, ec=EDGE, lw=.6, zorder=1))
hh = .27
xe = np.sqrt(R*R - hh*hh)
cross = [np.array([-hh/np.tan((2*j - 1)*beta), hh]) for j in range(1, N + 2)]      # wall crossings
# folded path inside the original wedge: fold the straight segments back across the walls
fold = [np.array([-xe, hh])]
for j, c in enumerate(cross):
    r = np.hypot(*c)
    ang = np.pi - beta if j % 2 == 0 else np.pi + beta
    fold.append(r*np.array([np.cos(ang), np.sin(ang)]))
fold.append(np.array([-xe, -hh]))
fold = np.array(fold)
cx.plot(fold[:, 0], fold[:, 1], color=RAMP[1], lw=.9, zorder=3)
cx.plot([-xe, xe], [hh, hh], color=BLUE, lw=1.6, zorder=5, solid_capstyle="butt")
arrow(cx, (-.93, hh), (-.80, hh), BLUE, 9)
arrow(cx, (.80, hh), (.93, hh), BLUE, 9)
arrow(cx, (-.80, -hh), (-.93, -hh), RAMP[1], 8)
for j, c in enumerate(cross, 1):
    cx.plot(*c, "o", ms=2.6, color=BLUE, zorder=6)
    cx.text(c[0] + {2: -.045, 3: .045}.get(j, 0), c[1] + .085, str(j), fontsize=SMALL, color=INK2, ha="center",
            va="center", zorder=7)
cx.add_patch(Arc((0, 0), .62, .62, theta1=-np.degrees(beta), theta2=np.degrees(beta), color=INK2, lw=.6, zorder=4))
cx.text(.36, 0, r"$2\beta$", fontsize=SMALL, color=INK2, ha="left", va="center", zorder=7)
cx.text(-.64, -.5, "wedge", fontsize=SMALL, color=INK2, ha="center", va="center")
cx.text(.60, -.5, "fourth image", fontsize=SMALL, color=INK2, ha="center", va="center")
fig.savefig(FIG / "uphi_reflections.pdf", metadata={
    "Title": "Separated reflections and the endpoint coupling",
    "Subject": "Single exponential reflection, three node solutions at increasing epsilon, and the unfolded path",
    "CreationDate": None, "ModDate": None,
})
plt.close(fig)

(DATA / "uphi_figures_metadata.json").write_text(json.dumps(META, indent=1))
t = META["tuning"]
r = META["reflections"]
print("Wrote", FIG / "uphi_tuning.pdf", "and", FIG / "uphi_reflections.pdf")
print("LaTeX text rendering:", "yes" if plt.rcParams["text.usetex"] else "no (mathtext fallback)")
print("excess example: nu = %.10f, regular epsilon = %.10f, eta = %.10f" % (t["nu"], t["eps_regular"], t["eta"]))
print("singular paths: w/Delta =", {k: round(v, 6) for k, v in t["w_singular"].items()})
print("two node family, zeta = 2: zeros of w", [[round(z, 6) for z in zz] for zz in t["family"]["zeros"]])
print("separated reflection values of w", [round(x, 6) for x in t["family"]["plateau"]])
print("n = 3: alpha_inf = %.10f, nu_inf = %.10f, eta_inf = %.10f" % (r["alpha_inf"], r["nu_inf"], r["eta_inf"]))
for b, dn, de in zip(r["branch"], r["nu_minus_nu_inf"], r["eta_minus_eta_inf"]):
    print("  epsilon = %.1f: nu = %.10f (nu - nu_inf = %.3e), eta = %.10f (eta - eta_inf = %.3e)"
          % (b["eps"], b["nu"], dn, b["eta"], de))
