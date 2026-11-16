#!/usr/bin/env python3
"""Make the supplement's two-panel endpoint-scaling validation figure.
Usage: python plot_endpoint_scaling.py --samples endpoint_scaling_samples.csv --summary endpoint_scaling_summary.json --output endpoint_scaling.pdf
Requires NumPy and Matplotlib. Numerical points come only from the saved ODE
and direct endpoint-quadrature data. Dashed curves use the analytic exponent
and fit one multiplicative normalization in 1e-12 <= S/S_ext <= 1e-8,
where S = (S+ - S-) - D* is the entropy-gap distance from the endpoint.
"""
import argparse,csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'mpl-cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator,NullFormatter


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
parser.add_argument('--summary',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
with args.samples.open() as f:rows=list(csv.DictReader(f))
reports=json.loads(args.summary.read_text())
reports={r['branch']:r for r in reports if r['configuration']['name']=='reference'}
_apply_figure_style(9,**{'axes.titlesize':10,'axes.labelsize':10,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'ps.fonttype':42,'axes.linewidth':.7,'xtick.major.width':.6,'ytick.major.width':.6,'savefig.facecolor':'white'})
fig,axs=plt.subplots(1,2,figsize=(6.65,2.65),sharex=True)
fig.subplots_adjust(left=.095,right=.985,bottom=.205,top=.79,wspace=.29)
styles={'deficit':('#0072B2','o','Deficit'),'excess':('#D55E00','D','Excess')}
handles=[]
for branch,(color,marker,title) in styles.items():
 report=reports[branch];p=report['predicted_p'];V0=sum(float(q) for q in report['parameters']['charges_squared'])
 data=[r for r in rows if r['branch']==branch]
 data=sorted(data,key=lambda r:float(r['gap_over_Sext']))
 x=np.array([float(r['gap_over_Sext']) for r in data]);t=np.array([float(r['temperature'])*np.sqrt(V0) for r in data]);m=np.array([float(r['mass'])/np.sqrt(V0) for r in data])
 fit=(x>=1e-12)&(x<=1e-8)
 ix=np.unique([int(np.argmin(abs(np.log10(x)-z))) for z in np.linspace(-12,-2,11)])
 ix=ix[(x[ix]>=7e-13)&(x[ix]<=1.4e-2)]
 xp=np.logspace(-12,-2,500)
 for ax,y,slope in zip(axs,[t,m],[p,p-1]):
  amplitude=np.exp(np.mean(np.log(y[fit])-slope*np.log(x[fit])))
  ax.loglog(xp,amplitude*xp**slope,color=color,linestyle=(0,(4,2.5)),linewidth=1.1,zorder=2)
  ax.loglog(x[ix],y[ix],linestyle='none',marker=marker,markersize=3.8,markeredgewidth=0,markerfacecolor=color,zorder=3)
 handles.append(Line2D([],[],color=color,marker=marker,markerfacecolor=color,markeredgewidth=0,markersize=4,linestyle='none',label=title+rf': $\eta={float(report["parameters"]["eta"]):.6f}$'))
for ax in axs:
 ax.set_xlim(7e-13,1.4e-2)
 ax.set_xticks(np.logspace(-12,-2,6))
 ax.set_xlabel(r'$\mathscr{S}/S_{\mathrm{ext}}$')
 ax.grid(True,which='major',color='.88',linewidth=.45,zorder=0)
 ax.tick_params(direction='in',top=True,right=True)
 ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5));ax.yaxis.set_minor_formatter(NullFormatter())
axs[0].set_ylabel(r'$\widehat T_+\sqrt{V_{\mathrm{eff}}^0}$')
axs[1].set_ylabel(r'$\widehat M/\sqrt{V_{\mathrm{eff}}^0}$')
axs[0].set_title('(a) Temperature',loc='left',pad=7)
axs[1].set_title('(b) Mass',loc='left',pad=7)
handles.append(Line2D([],[],color='.25',linestyle=(0,(4,2.5)),linewidth=1.1,label='Analytic power'))
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,1.005),ncol=3,frameon=False,fontsize=8.7,handlelength=1.55,columnspacing=1.35)
args.output.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(args.output,metadata={'Title':'Numerical validation of fixed-orbit endpoint scaling','Author':'Goldstein, Jejjala and Nampuri','Subject':'Direct endpoint quadrature on a deficit and an excess branch; dashed analytic powers have fitted amplitudes.'})
fig.savefig(args.output.with_suffix('.png'),dpi=220)
print(args.output)
