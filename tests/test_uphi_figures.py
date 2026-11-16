"""Fast checks of the (U, phi) solver used for the Supplement figures."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_dynamics():
    """Load only the dynamics part of plot_uphi_figures.py (no plotting, no argument parsing)."""
    src = (ROOT / 'uphi_figures' / 'plot_uphi_figures.py').read_text()
    start = src.index('# ---------------------------------------------------------------------------------------------'
                      '-- dynamics')
    end = src.index('# ---------------------------------------------------------------------------------------------'
                    '-- style')
    namespace = {}
    exec('import numpy as np\nfrom scipy.integrate import solve_ivp\nfrom scipy.optimize import brentq\n'
         + src[start:end], namespace)
    return namespace


def test_excess_example_is_a_regular_brake_orbit():
    d = _load_dynamics()
    m = d['Model'](np.sqrt(7), -2*np.sqrt(7), 2.0, 1.0)
    eps = d['brentq'](lambda e: d['shoot'](m, e)['w'], 0.3, 0.6, xtol=1e-13, rtol=1e-13)
    out = d['shoot'](m, eps)
    assert abs(eps - 0.44279366227) < 1e-9
    assert abs(out['eta'] - 1.02205318802) < 1e-8
    assert out['nodes'] == 2 and abs(out['phi_out'] - eps) < 1e-8


def test_separated_reflection_limit_of_exit_velocity():
    d = _load_dynamics()
    m = d['ratio'](2.3, 2.0)
    b1, b2 = m.beta
    assert abs(d['shoot'](m, 9.0)['w'] - np.sin(4*b1 + 2*b2 - np.pi)) < 1e-8
