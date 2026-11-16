"""Shared LaTeX typography for the manuscript figures.

``apply()`` switches Matplotlib to LaTeX text rendering (Computer Modern, with
amsmath) when a working LaTeX installation is available, and otherwise falls
back to Matplotlib's built-in Computer Modern mathtext, so every script still
runs without TeX. Labels are written so that they are valid in both modes.

LaTeX mode needs ``latex`` on the PATH and the cm-super fonts (Debian/Ubuntu:
``apt install cm-super``; TeX Live: ``tlmgr install cm-super type1cm``).
Set the environment variable ENTROPY_PRODUCTS_NO_TEX=1 to force the fallback.
"""
import os
import shutil

import matplotlib
import matplotlib.pyplot as plt

_STATE = {}


PREAMBLE = r'\usepackage{amsmath}\usepackage{amssymb}\usepackage{mathrsfs}'


def latex_available():
    """True if Matplotlib can typeset a test string with LaTeX."""
    if 'tex' in _STATE:
        return _STATE['tex']
    ok = False
    if os.environ.get('ENTROPY_PRODUCTS_NO_TEX', '') in ('', '0') and shutil.which('latex'):
        try:
            from matplotlib.texmanager import TexManager
            with matplotlib.rc_context({'text.usetex': True, 'font.family': 'serif',
                                        'text.latex.preamble': PREAMBLE}):
                TexManager.get_text_width_height_descent(r'$\alpha_1\mathscr{S}$ test', 10)
            ok = True
        except Exception:
            ok = False
    _STATE['tex'] = ok
    return ok


def apply(size=8, **overrides):
    """Set LaTeX (or Computer Modern mathtext) typography; return True if LaTeX is used."""
    tex = latex_available()
    rc = {
        'font.family': 'serif',
        'font.size': size,
        'axes.labelsize': size + 1,
        'axes.titlesize': size + .2,
        'xtick.labelsize': size - .6,
        'ytick.labelsize': size - .6,
        'legend.fontsize': size - .5,
        'pdf.fonttype': 42,
        'axes.formatter.use_mathtext': True,
    }
    if tex:
        rc.update({'text.usetex': True,
                   'text.latex.preamble': PREAMBLE})
    else:
        rc.update({'text.usetex': False, 'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
                   'font.serif': ['cmr10', 'Computer Modern Roman', 'DejaVu Serif']})
    rc.update(overrides)
    plt.rcParams.update(rc)
    return tex
