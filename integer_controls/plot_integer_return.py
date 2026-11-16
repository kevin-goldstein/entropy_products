"""Plot both four-node legs at rho=5; the epsilon<0 leg returns through integer nu=4.

Usage: python plot_integer_return.py --data-dir reference_data --output fold_return.pdf
"""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    from .output_paths import fresh_path
except ImportError:
    from output_paths import fresh_path

HERE=Path(__file__).resolve().parent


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


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=HERE/'reference_data')
    parser.add_argument('--output',type=Path,default=HERE/'results/fold_return.pdf')
    args=parser.parse_args(argv)
    sources=[args.data_dir.resolve()/name for name in ('rho5_four_node_branch.csv','validation.json','rho5_four_node_branch_positive.csv')]
    try:
        output=fresh_path(args.output,inputs=sources)
    except ValueError as exc:
        parser.error(str(exc))
    for source in sources:
        if not source.is_file():parser.error('Missing input: '+str(source))
    with sources[0].open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    report=json.loads(sources[1].read_text())
    with sources[2].open(newline='') as stream:
        prow=list(csv.DictReader(stream))
    px=np.array([float(r['nu']) for r in prow]);py=np.array([float(r['eta']) for r in prow])
    pa=np.array([abs(float(r['epsilon'])) for r in prow]);pend=report['positive_endpoint']
    x=np.array([float(r['nu']) for r in rows]);y=np.array([float(r['eta']) for r in rows])
    return_point=next(r for r in reversed(report['fixed_integer_checks']) if r['rho']==5)
    fold=report['fold'];end=report['endpoint']
    # Include independently solved special points in amplitude order.
    curve=[(abs(float(r['epsilon'])),float(r['nu']),float(r['eta'])) for r in rows]
    curve += [(abs(return_point['epsilon']),return_point['nu'],return_point['eta']),
              (abs(fold['epsilon']),fold['nu'],fold['eta'])]
    curve=sorted(curve);a,x,y=np.array(curve).T
    _apply_figure_style(10,**{'axes.labelsize':12,'ps.fonttype':42,'axes.spines.top':False,
                              'axes.spines.right':False,'xtick.direction':'out','ytick.direction':'out'})
    fig,ax=plt.subplots(figsize=(5.3,3.4),layout='constrained')
    blue='#2166ac';red='#b2182b';gray='#777777';green='#1b7837'
    ax.axhline(1,color=gray,lw=.8,ls=(0,(3,3)),zorder=0)
    ax.axvline(4,color=gray,lw=.8,ls=(0,(3,3)),zorder=0)
    ax.plot(x,y,color=blue,lw=2.0,zorder=2)
    ax.plot(px,py,color=green,lw=2.0,zorder=2)
    ax.plot([pend['nu']],[pend['eta']],marker='D',ms=6,color=green,mec='white',mew=.5,zorder=5)
    for center in [.3,.7]:
        idx=int(np.argmin(abs(pa-center)));lo=max(0,idx-2);hi=min(len(pa)-1,idx+2)
        ax.annotate('',xy=(px[hi],py[hi]),xytext=(px[lo],py[lo]),
                    arrowprops={'arrowstyle':'-|>','color':green,'lw':1.6,'mutation_scale':11})
    ax.plot([4],[1],marker='o',ms=6,mfc='white',mec=blue,mew=1.5,zorder=5)
    ax.plot([return_point['nu']],[return_point['eta']],marker='*',ms=11,
            color=red,mec='white',mew=.5,zorder=6)
    ax.plot([end['nu']],[end['eta']],marker='D',ms=6,color=blue,
            mec='white',mew=.5,zorder=5)
    # Two unobtrusive arrows show the increasing-amplitude traversal.
    for center in [.1,.9]:
        idx=int(np.argmin(abs(a-center)))
        lo=max(0,idx-2);hi=min(len(a)-1,idx+2)
        ax.annotate('',xy=(x[hi],y[hi]),xytext=(x[lo],y[lo]),
                    arrowprops={'arrowstyle':'-|>','color':blue,'lw':1.6,'mutation_scale':11})
    ax.annotate(r'RN limit',xy=(4,1),xytext=(4.35,1.06),fontsize=9,
                arrowprops={'arrowstyle':'-','lw':.65,'color':gray},ha='left',va='center')
    ax.annotate(r'return at $\nu=4$',xy=(4,return_point['eta']),xytext=(4.35,1.16),fontsize=9,
                arrowprops={'arrowstyle':'-','lw':.65,'color':gray},ha='left',va='center')
    ax.annotate('fold',xy=(fold['nu'],fold['eta']),xytext=(3.80,1.10),fontsize=9,
                arrowprops={'arrowstyle':'-','lw':.65,'color':gray},ha='center',va='center')
    ax.annotate('large amplitude limits',xy=(end['nu'],end['eta']),xytext=(4.35,1.50),fontsize=9,
                arrowprops={'arrowstyle':'-','lw':.65,'color':gray},ha='left',va='center')
    ax.annotate('',xy=(pend['nu'],pend['eta']),xytext=(4.99,1.50),
                arrowprops={'arrowstyle':'-','lw':.65,'color':gray})
    ax.text(4.35,1.655,r'$(\alpha_1,\alpha_2)=(s,-5s)$, $n=4$',ha='left',va='top',fontsize=10)
    ax.text(4.30,1.25,r'$\epsilon<0$',color=blue,ha='left',va='center',fontsize=11)
    ax.text(5.40,1.135,r'$\epsilon>0$',color=green,ha='left',va='center',fontsize=11)
    ax.set(xlim=(3.7,6.05),ylim=(.975,1.67),xlabel=r'$\nu$',ylabel=r'$\eta=S_+S_-/S_{\mathrm{ext}}^2$')
    ax.set_xticks([4.0,4.5,5.0,5.5,6.0]);ax.set_yticks([1.,1.2,1.4,1.6])
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={'Title':'Both four-node legs; the epsilon<0 leg returns through integer nu',
                                     'Author':'','CreationDate':None,'ModDate':None})
    plt.close(fig)
    print(output)
    return 0

if __name__=='__main__':raise SystemExit(main())
