#!/usr/bin/env python3
"""Plot direct numerical continuation of both cold ends of one fixed-eta orbit.

The input is the saved full-orbit numerical sample, not an asymptotic model.
Usage: python plot_cold_family.py --samples SAMPLES.csv --output FIGURE.pdf
"""
import argparse, csv, os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'mpl-cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter


def _apply_figure_style(size, **overrides):
    """Use figure_scripts/figure_style.py (LaTeX text) from the repository; fall back to Computer Modern mathtext.

    The repository root is found from ENTROPY_PRODUCTS_ROOT or by searching upward from this file, so the
    script also works from the copied workspace that run_updates.py creates.
    """
    import importlib.util
    import os as _os
    here = Path(__file__).resolve()
    roots = [Path(_os.environ['ENTROPY_PRODUCTS_ROOT'])] if _os.environ.get('ENTROPY_PRODUCTS_ROOT') else []
    for root in roots + list(here.parents):
        path = root / 'figure_scripts' / 'figure_style.py'
        if path.is_file():
            spec = importlib.util.spec_from_file_location('figure_style', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.apply(size, **overrides)
    import matplotlib.pyplot as _plt
    _plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10', 'DejaVu Serif'],
                          'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
                          'axes.formatter.use_mathtext': True, 'font.size': size, 'pdf.fonttype': 42})
    _plt.rcParams.update(overrides)
    return False


parser=argparse.ArgumentParser()
parser.add_argument('--samples',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
with args.samples.open() as f:
    rows=list(csv.DictReader(f))
_apply_figure_style(9,**{'axes.titlesize':9.5,'axes.labelsize':10,
    'xtick.labelsize':8,'ytick.labelsize':8,'ps.fonttype':42,
    'axes.linewidth':.7,'xtick.major.width':.6,'ytick.major.width':.6,
    'savefig.facecolor':'white'})
fig,axs=plt.subplots(2,2,figsize=(6.65,4.6),sharex=True)
fig.subplots_adjust(left=.115,right=.98,bottom=.12,top=.84,hspace=.42,wspace=.32)
handles=[]
styles={'runaway':('#0072B2','o','Finite-area end'),
        'large_area':('#D55E00','D','Large-area end')}
for end,(color,marker,label) in styles.items():
    data=sorted([r for r in rows if r['end']==end],key=lambda r:float(r['temperature']))
    get=lambda key:np.array([float(r[key]) for r in data])
    x=get('temperature')*np.sqrt(2.)
    ys=[get('mass')/np.sqrt(2.),(get('Splus')-get('Sminus'))/(2*np.pi),
        get('phi_infinity'),2*get('scalar_ricci_E1')]
    # Mark a sparse logarithmic subset; draw every saved numerical sample.
    ix=np.unique([int(np.argmin(abs(np.log(x)-z))) for z in np.linspace(np.log(x[0]),np.log(x[-1]),18)])
    for j,(ax,y) in enumerate(zip(axs.flat,ys)):
        ax.plot(x,y,color=color,lw=1.2)
        ax.plot(x[ix],y[ix],linestyle='none',marker=marker,markersize=3,
                markeredgewidth=.75,markerfacecolor='white',markeredgecolor=color)
        ax.set_xscale('log')
        if j!=2:
            ax.set_yscale('log')
    handles.append(Line2D([],[],color=color,marker=marker,markerfacecolor='white',
                    markersize=3.5,lw=1.2,label=label))
labels=[r'$\widehat M/\sqrt{V_{\mathrm{eff}}^0}$',
        r'$(S_+-S_-)/S_{\mathrm{ext}}$',r'$\phi_\infty$',
        r'$V_{\mathrm{eff}}^0\,\mathcal{F}_+$']
titles=['(a) ADM mass','(b) Horizon entropy gap',
        '(c) Asymptotic scalar','(d) Infaller scalar focusing']
for j,(ax,label,title) in enumerate(zip(axs.flat,labels,titles)):
    ax.set_ylabel(label)
    ax.set_title(title,loc='left',pad=7,fontsize=9)
    ax.grid(True,which='major',color='.88',linewidth=.45)
    ax.tick_params(direction='in',top=True,right=True)
    ax.set_xlim(1.2e-6,2.3e-2)
    ax.set_xticks([1e-5,1e-4,1e-3,1e-2])
    if j!=2:
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
        ax.yaxis.set_minor_formatter(NullFormatter())
for ax in axs[-1]:
    ax.set_xlabel(r'$\widehat T_+\sqrt{V_{\mathrm{eff}}^0}$')
axs[1,0].axhline(.2,color='.55',ls=(0,(2,2)),lw=.7,zorder=0)
axs[1,0].set_ylim(0,None)
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.965),
           ncol=2,frameon=False,fontsize=9,handlelength=2,columnspacing=2)
fig.text(.55,.988,r'One family: $\eta=0.99985996647422$, $\phi_+=0.2$',
         ha='center',va='top',fontsize=10)
args.output.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(args.output,metadata={'Title':'Two cold ends of one fixed-eta black-hole family',
    'Subject':'Numerical continuation at fixed charges, coupling and horizon scalar; asymptotic scalar varies.'})
fig.savefig(args.output.with_suffix('.png'),dpi=220)
print(args.output)
