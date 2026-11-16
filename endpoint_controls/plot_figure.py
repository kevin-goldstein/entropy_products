"""Build the Letter's PDF Figure 1 from checked branch data.

Usage: python plot_figure.py [--data-dir PATH] [--output path/to/product_branches.pdf]
"""
import argparse
import csv
import sys
import json
import os
import tempfile
from pathlib import Path
import numpy as np
_cache = tempfile.TemporaryDirectory(prefix='entropy-products-mpl-')
os.environ.setdefault('MPLCONFIGDIR', _cache.name)
os.environ.setdefault('XDG_CACHE_HOME', _cache.name)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if __package__:
    from .endpoints import endpoint, symmetric_endpoint
else:
    from endpoints import endpoint, symmetric_endpoint

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REFERENCE_DATA=HERE/'reference_data'
SYMMETRIC_SOURCE=ROOT/'figure_scripts'/'figure_data'/'branch_trace.csv'
DEFAULT_OUTPUT=ROOT/'results'/'figure_scripts'/'product_branches.pdf'
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from figure_scripts.figure_style import apply as apply_style
COLORS=['#2166ac','#d66029','#158467','#b78900','#bc4e8b']
INK='#242424'


def read_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def branch(name, data_dir):
    return np.array(sorted((float(r['epsilon']),float(r['nu']),float(r['eta']))
                           for r in read_rows(data_dir/name)))


def arrow(ax,start,end,color):
    ax.annotate('',xy=end,xytext=start,
                arrowprops={'arrowstyle':'-|>','mutation_scale':7,
                            'lw':1.1,'color':color},zorder=7)


def main(output=DEFAULT_OUTPUT, data_dir=REFERENCE_DATA, symmetric_source=SYMMETRIC_SOURCE):
    output, data_dir, symmetric_source = Path(output), Path(data_dir), Path(symmetric_source)
    # Keep numerical/reference data distinct from generated presentation outputs.
    target = output.resolve()
    if target == HERE.resolve() or HERE.resolve() in target.parents:
        raise ValueError('Choose an output outside the endpoint_controls source/data tree')
    if output.suffix.lower() != '.pdf':
        raise ValueError('The figure output must use the .pdf extension')
    # LaTeX typography when available, Computer Modern mathtext otherwise.
    apply_style(8,**{'axes.labelsize':9,'axes.titlesize':8.6,
                     'xtick.labelsize':7.4,'ytick.labelsize':7.4,
                     'axes.linewidth':.6,'axes.edgecolor':INK,
                     'text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK})
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.55))
    fig.subplots_adjust(left=.071,right=.992,bottom=.19,top=.875,wspace=.36)
    for ax in axes:
        ax.set_xlabel(r'$\nu$',labelpad=2)
        ax.grid(color='#e9e9e9',linewidth=.45)
        ax.set_axisbelow(True)
        for spine in ['top','right']:
            ax.spines[spine].set_visible(False)
        ax.tick_params(length=3,width=.6,pad=2)
    ax=axes[0]
    for i,n in enumerate(range(3,8)):
        samples=sorted((float(r['epsilon']),float(r['nu']),float(r['eta']))
                       for r in read_rows(symmetric_source)
                       if int(r['n'])==n)
        rows=np.array([(0.,n,1.)]+samples)
        ax.plot(rows[:,1],rows[:,2],color=COLORS[i],lw=1.25)
        ax.plot(n,1.,'o',ms=3.6,mfc='white',mec=COLORS[i],mew=.9,zorder=5)
        nu,eta=symmetric_endpoint(n)
        ax.plot(nu,eta,'D',ms=4.2,color=COLORS[i],mec='white',mew=.45,zorder=6)
        ax.text(n,1.007,str(n),ha='center',va='bottom',fontsize=7,color=COLORS[i])
        if n==6:
            j=np.argmin(abs(rows[:,0]-.7))
            arrow(ax,rows[j,1:],rows[min(j+3,len(rows)-1),1:],COLORS[i])
    limit=np.exp(4)/64
    ax.axhline(limit,color='#686868',lw=.7,ls=(0,(3,2)))
    ax.text(7.3,limit+.005,r'$e^4/64$',fontsize=7,ha='right',va='bottom')
    ax.text(2.81,1.007,r'$n=$',ha='right',va='bottom',fontsize=7)
    ax.set(xlim=(2.7,7.4),ylim=(.84,1.025))
    ax.set_yticks([.85,.9,.95,1.])
    ax.set_ylabel(r'$\eta=S_+S_-/S_{\mathrm{ext}}^2$',labelpad=2)
    ax.set_title(r'(a) Symmetric, $\alpha_1=-\alpha_2$',loc='left',pad=8)

    ax=axes[1]
    for n,color in [(2,COLORS[0]),(3,COLORS[1])]:
        rows=branch(f'branch_s_-2s_n{n}.csv',data_dir)
        rows=np.array(sorted([tuple(r) for r in rows]+[(0.,float(n),1.)]))
        ax.plot(rows[:,1],rows[:,2],color=color,lw=1.25)
        ax.plot(n,1.,'o',ms=3.6,mfc='white',mec=color,mew=.9,zorder=5)
        for side in ([-1,1] if n==2 else [1]):
            end=endpoint(2,n,side)
            ax.plot(end['nu'],end['eta'],'D',ms=4.2,color=color,mec='white',mew=.45,zorder=6)
    ax.axhline(1.,color='#777777',lw=.65,ls=(0,(3,2)))
    ax.plot((np.sqrt(29)-1)/2,1.0220531880176,'*',ms=7,
            mfc='#bd2939',mec='white',mew=.5,zorder=7)
    ax.text(1.96,1.165,'Two nodes',fontsize=7,ha='center')
    ax.text(3.08,1.085,'Three\nnodes',fontsize=7,ha='center',va='bottom')
    ax.set(xlim=(1.72,3.24),ylim=(.905,1.235))
    ax.set_xticks([2.,2.5,3.])
    ax.set_yticks([.95,1.,1.1,1.2])
    ax.set_title(r'(b) $(\alpha_1,\alpha_2)=(s,-2s)$',loc='left',pad=8)

    ax=axes[2]
    rows=branch('branch_s_-3s_n4.csv',data_dir)
    rows=rows[rows[:,0]<0][::-1]
    checks=json.loads((data_dir/'validation.json').read_text())
    fold=checks['fold']
    rows=np.array(sorted([tuple(r) for r in rows]+
                        [(0.,4.,1.),(fold['epsilon'],fold['nu'],fold['eta'])],reverse=True))
    ax.plot(rows[:,1],rows[:,2],color=COLORS[0],lw=1.25)
    ax.plot(4.,1.,'o',ms=3.6,mfc='white',mec=COLORS[0],mew=.9,zorder=5)
    end=endpoint(3,4,-1)
    ax.plot(end['nu'],end['eta'],'D',ms=4.2,color=COLORS[0],mec='white',mew=.45,zorder=6)
    ax.axhline(1.,color='#777777',lw=.65,ls=(0,(3,2)))
    ax.axvline(3.85,color='#999999',lw=.65,ls=(0,(2,2)),zorder=1)
    ax.text(3.85,1.133,r'$\nu=3.85$',fontsize=6.8,ha='center',va='top')
    for row in checks['fixed_theory'][-2:]:
        ax.plot(row['nu'],row['eta'],'o',ms=3.1,mfc='#bd2939',mec='white',mew=.4,zorder=8)
    ax.annotate('Fold',xy=(fold['nu'],fold['eta']),xytext=(3.785,1.018),
                fontsize=6.8,ha='center',arrowprops={'arrowstyle':'-',
                'lw':.6,'color':INK},zorder=8)
    j=np.argmin(abs(rows[:,0]+.7))
    arrow(ax,rows[j,1:],rows[min(j+3,len(rows)-1),1:],COLORS[0])
    ax.text(3.99,1.075,r'$n=4$'+'\n'+r'$\epsilon<0$',ha='right',fontsize=7)
    ax.set(xlim=(3.745,4.025),ylim=(.985,1.14))
    ax.set_xticks([3.8,3.9,4.])
    ax.set_yticks([1.,1.05,1.1])
    ax.set_title(r'(c) $(\alpha_1,\alpha_2)=(s,-3s)$',loc='left',pad=8)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    print(output)


def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--data-dir',type=Path,default=REFERENCE_DATA,
                        help='branch CSVs and validation.json (default: supplied reference data)')
    parser.add_argument('--symmetric-source',type=Path,default=SYMMETRIC_SOURCE)
    args=parser.parse_args(argv)
    main(args.output,args.data_dir,args.symmetric_source)
    return 0


if __name__=='__main__':
    raise SystemExit(cli())
