#!/usr/bin/env python3
"""Audit dominant-charge endpoint ratios from recorded exterior solutions.

No ODE is rerun and no predicted exponent is used to reconstruct the data.
Inner entropy is inherited from the independently matched seed product.
Run with Python 3; optional --plot requires Matplotlib. In the distribution,
keep this file in its gm_endpoint/ subdirectory and run it from anywhere.
Explicit --validation-dir and --output-dir options support other layouts.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def default_validation_dir():
    """Use the packaged validation tree; other layouts require --validation-dir."""
    if (HERE.parent/'numerics/branch_parameters.json').is_file():
        return HERE.parent
    return None


def load_csv(path):
    with path.open() as f:
        return [{k: (v if k in ('branch', 'end', 'evaluation') else float(v))
                 for k, v in r.items()} for r in csv.DictReader(f)]


def fit(rows, key):
    xs = [math.log(r['gap_over_Sext']) for r in rows]
    ys = [math.log(r[key]) for r in rows]
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    slope = sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
    intercept = my-slope*mx
    return dict(slope=slope, intercept=intercept,
                max_log_residual=max(abs(y-intercept-slope*x) for x,y in zip(xs,ys)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--validation-dir', type=Path, default=default_validation_dir(),
                        help='Directory containing numerics/, interior/, and cold_family/.')
    parser.add_argument('--output-dir', type=Path, default=HERE,
                        help='Destination for audit records and optional plots (default: script directory).')
    args = parser.parse_args()
    if args.validation_dir is None:
        parser.error('Could not locate validation data; provide --validation-dir.')
    source=args.validation_dir.resolve()
    output=args.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    sources = [source/'numerics/branch_parameters.json',
               source/'numerics/endpoint_scaling_samples.csv',
               source/'numerics/endpoint_scaling_summary.json',
               source/'cold_family/numerics/full_orbit_samples.csv']
    pars = json.loads(sources[0].read_text())
    original = load_csv(sources[1])
    validations = json.loads(sources[2].read_text())
    report = {'sources': {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
              'method': 'Post-processing of saved numerical ODE solutions; no ODE rerun.',
              'definitions': {'Q_dressed': '|Q_d| exp(alpha_d phi_infinity/2)',
                              'p': '4/(4+alpha_d^2)', 'area': 'A_h=4 S_h (G=1)',
                              'inner_entropy': 'eta S_ext^2/Splus, inherited from the matched interior'},
              'limits': {'M_over_Qdressed': 'sqrt(p)', 'Sigma_over_M': '-alpha_d/2',
                         'area_over_Qdressed_squared': '0',
                         'T_Qdressed_and_TM_power_in_gap': '2p-1',
                         'area_over_Qdressed_squared_power_in_gap': '2(1-p)'},
              'limitations': [
                  'These are asymptotic observable ratios, not a test of convergence of the full metric or fields.',
                  'Inner entropy and horizon areas use the exact product relation; they do not independently test inner regularity.',
                  'Agreement at the last sample is limited by the numerical error of the saved ODE solution.',
                  'Dimensionful T tends to zero at fixed bare charges; T Q_dressed and TM diverge for |alpha_d|>2.',
                  'Identifying the complete limiting geometry as Gibbons-Maeda requires additional analysis.'],
              'branches': []}
    allrows=[]
    for par in pars:
        name=par['branch']
        alpha=math.sqrt(2*float(par['nu'])*(float(par['nu'])+1)) if 'nu' in par else math.sqrt(7)
        charges=list(map(float,par['charges_squared']))
        p=4/(4+alpha*alpha)
        Sext=math.pi*sum(charges)
        eta=float(par['eta'])
        rows=[]
        for row in original:
            if row['branch'] != name:
                continue
            phi=row['phi_infinity']
            qd=math.sqrt(charges[0])*math.exp(alpha*phi/2)
            M,T,Sigma=row['mass'],row['temperature'],row['scalar_charge']
            Sp=row['Splus']; Sm=eta*Sext*Sext/Sp
            rows.append(dict(branch=name,phi_infinity=phi,gap_over_Sext=row['gap_over_Sext'],
                             Q_dressed=qd,mass=M,temperature=T,scalar_charge=Sigma,
                             mass_over_Qdressed=M/qd,mass_ratio_relative_error=M/qd/math.sqrt(p)-1,
                             Sigma_over_M=Sigma/M,scalar_ratio_relative_error=(Sigma/M)/(-alpha/2)-1,
                             area_plus_over_Qdressed_squared=4*Sp/(qd*qd),
                             area_minus_over_Qdressed_squared=4*Sm/(qd*qd),
                             T_Qdressed=T*qd,TM=T*M,T_bare_scale=T*math.sqrt(sum(charges)),
                             constraint_relative=row['constraint_relative']))
        windows=[]
        for lower,upper in [(1e-8,1e-4),(1e-10,1e-6),(1e-12,1e-8)]:
            subset=[r for r in rows if lower<=r['gap_over_Sext']<=upper]
            predictions={'T_Qdressed':2*p-1,'TM':2*p-1,
                         'area_plus_over_Qdressed_squared':2*(1-p),
                         'area_minus_over_Qdressed_squared':2*(1-p),'T_bare_scale':p}
            fits={key:dict(**fit(subset,key),expected=power) for key,power in predictions.items()}
            for result in fits.values():
                result['slope_minus_expected']=result['slope']-result['expected']
            windows.append(dict(gap_range=[lower,upper],sample_count=len(subset),
                                phi_range=[subset[0]['phi_infinity'],subset[-1]['phi_infinity']],
                                max_relative_mass_error=max(abs(r['mass_ratio_relative_error']) for r in subset),
                                max_relative_scalar_error=max(abs(r['scalar_ratio_relative_error']) for r in subset),
                                fits=fits))
        threshold=2e-5 if name=='deficit' else 5e-6
        last_failure=max((i for i,r in enumerate(rows)
                          if max(abs(r['mass_ratio_relative_error']),abs(r['scalar_ratio_relative_error']))>threshold),default=-1)
        start=rows[last_failure+1] if last_failure+1<len(rows) else None
        ref=next(v for v in validations if v['branch']==name and v['configuration']['name']=='reference')
        comparisons=[v['comparison_to_reference'] for v in validations
                     if v['branch']==name and 'comparison_to_reference' in v]
        branch=dict(branch=name,alpha_dominant=alpha,p=p,target_mass_ratio=math.sqrt(p),
                    target_scalar_ratio=-alpha/2,temperature_dimensionless_power=2*p-1,
                    normalized_area_power=2*(1-p),samples=len(rows),
                    phi_range=[rows[0]['phi_infinity'],rows[-1]['phi_infinity']],
                    gap_range=[rows[-1]['gap_over_Sext'],rows[0]['gap_over_Sext']],
                    fit_windows=windows,last_sample=rows[-1],
                    sample_nearest_gap_1e_minus_12=min(rows,key=lambda r:abs(math.log(r['gap_over_Sext']/1e-12))),
                    recommendation_relative_tolerance=threshold,
                    first_sample_after_which_both_ratios_meet_tolerance=start,
                    saved_reference_max_constraint=ref['max_relative_constraint'],
                    saved_max_mass_refinement_difference=max(v['mass'] for v in comparisons),
                    saved_max_scalar_ratio_refinement_difference=max(v['Sigma_over_M'] for v in comparisons))
        report['branches'].append(branch)
        allrows.extend(rows)
    cold=load_csv(sources[3])
    large=min((r for r in cold if r['end']=='large_area'),key=lambda r:r['temperature'])
    report['symmetric_large_area_check']={
        'temperature':large['temperature'],'mass':large['mass'],
        'TM':large['temperature']*large['mass'],'TM_expected':1/(8*math.pi),
        'TM_relative_error':large['temperature']*large['mass']*8*math.pi-1,
        'outer_area_over_16piM2':large['Splus']/(4*math.pi*large['mass']**2),
        'Sigma_over_M':large['scalar_charge']/large['mass'],
        'limitation':'Checks leading Schwarzschild observable ratios for this recorded symmetric orbit, not full geometry.'}
    with (output/'gm_scaling_samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    (output/'gm_scaling_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['Dominant-charge endpoint audit','==============================',
           'Qdressed = |Q_d| exp(alpha_d phi_infinity/2); A_h=4 S_h.',
           'No ODE rerun: post-processing of saved endpoint solutions.',
           'The fit window is 1e-12 <= S/Sext <= 1e-8, with S = (S+ - S-) - D*.','']
    for b in report['branches']:
        w=b['fit_windows'][-1]; e=b['last_sample']; s=b['first_sample_after_which_both_ratios_meet_tolerance']
        lines.extend([b['branch'],f" alpha={b['alpha_dominant']:.12g}, p={b['p']:.12g}",
          f" M/Qdressed -> {b['target_mass_ratio']:.12g}; Sigma/M -> {b['target_scalar_ratio']:.12g}",
          f" Window n={w['sample_count']}, phi={w['phi_range']}, max relative errors {w['max_relative_mass_error']:.5g}, {w['max_relative_scalar_error']:.5g}",
          f" TQdressed fitted gap slope {w['fits']['T_Qdressed']['slope']:.12g}, prediction {b['temperature_dimensionless_power']:.12g}",
          f" TM fitted gap slope {w['fits']['TM']['slope']:.12g}",
          f" Areas/Qdressed^2 fitted slopes {w['fits']['area_plus_over_Qdressed_squared']['slope']:.12g}, {w['fits']['area_minus_over_Qdressed_squared']['slope']:.12g}; prediction {b['normalized_area_power']:.12g}",
          f" Final phi={e['phi_infinity']:.8g}: A+/Qdressed^2={e['area_plus_over_Qdressed_squared']:.6g}, A-/Qdressed^2={e['area_minus_over_Qdressed_squared']:.6g}, TM={e['TM']:.6g}, TQdressed={e['T_Qdressed']:.6g}",
          f" Both ratios remain within recommendation tolerance {b['recommendation_relative_tolerance']} from sampled phi={s['phi_infinity']:.8g} onward.",
          f" Saved max relative mass/scalar-ratio refinement changes: {b['saved_max_mass_refinement_difference']:.4g}, {b['saved_max_scalar_ratio_refinement_difference']:.4g}.",''])
    lines += ['Interpretation: both worked branches have |alpha_d|>2, so TM and TQdressed diverge while T at fixed bare charges tends to zero.',
              'The observed ratios and shrinking normalized areas are consistent with extremal single-charge Gibbons-Maeda scaling.',
              'These records do not validate convergence of the complete geometry to a Gibbons-Maeda solution.',
              'The data support better asymptotic agreement than 2e-5 / 5e-6, but last-point machine precision is not a certified error bound.',
              'The inner area is reconstructed via the exact seed product; it is not separately integrated here.']
    (output/'gm_scaling_audit.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        _apply_figure_style(10,**{'axes.labelsize':11,'axes.titlesize':10.5,'legend.fontsize':9.5})
        fig,axes=plt.subplots(1,2,figsize=(8.8,3.65),constrained_layout=True)
        for name,color in [('deficit','#246ba8'),('excess','#bc5726')]:
            rr=[r for r in allrows if r['branch']==name and 1e-14<=r['gap_over_Sext']<=1e-2]
            xs=[r['gap_over_Sext'] for r in rr]
            axes[0].loglog(xs,[r['T_bare_scale'] for r in rr],color=color,label=name.capitalize(),lw=2)
            axes[1].loglog(xs,[r['T_Qdressed'] for r in rr],color=color,label=name.capitalize(),lw=2)
        for ax in axes:
            ax.set_xlim(1e-2,1e-14)
            ax.set_xlabel(r'$\mathscr{S}/S_{\rm ext}$  (toward endpoint $\rightarrow$)')
            ax.grid(True,which='major',alpha=.2)
            ax.legend(frameon=False)
        axes[0].set_ylabel(r'$\widehat{T}_+\sqrt{V_{\rm eff}^{0}}$')
        axes[0].set_title('Fixed bare-charge scale')
        axes[1].set_ylabel(r'$\widehat{T}_+\mathcal{Q}_{\rm d}$')
        axes[1].set_title('Dominant dressed-charge scale')
        fig.savefig(output/'temperature_scales.png',dpi=180)
        fig.savefig(output/'temperature_scales.pdf')
        plt.close(fig)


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


if __name__=='__main__':
    main()
