#!/usr/bin/env python3
"""Run the scientific calculations, endpoint controls and integer-return controls.

Fresh files are written beneath results/ by default. The scientific calculations
can also be run directly with scientific_code/run.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from scientific_code.run import TASKS as SCIENTIFIC_TASKS
from scientific_code.run import QUICK as SCIENTIFIC_QUICK
from scientific_code.run import SLOW, environment

ROOT = Path(__file__).resolve().parent
ENDPOINT_TASKS = ['endpoint_formulas', 'endpoint_branches',
                  'endpoint_validation', 'plot_product_branches']
INTEGER_TASKS = ['integer_returns', 'integer_validation', 'plot_integer_return']
TASKS = list(SCIENTIFIC_TASKS) + ENDPOINT_TASKS + INTEGER_TASKS
REFERENCE_DATA = ROOT / 'endpoint_controls' / 'reference_data'
INTEGER_REFERENCE_DATA = ROOT / 'integer_controls' / 'reference_data'
PLOT_INPUTS = ('branch_s_-2s_n2.csv', 'branch_s_-2s_n3.csv',
               'branch_s_-3s_n4.csv', 'validation.json')


def selection(mode):
    if mode == 'endpoints':
        return ENDPOINT_TASKS.copy()
    if mode == 'integers':
        return INTEGER_TASKS.copy()
    if mode == 'quick':
        return list(SCIENTIFIC_QUICK) + [
            'endpoint_formulas', 'endpoint_validation', 'plot_product_branches',
            'integer_validation', 'plot_integer_return']
    return [name for name in TASKS if mode == 'full' or name not in SLOW]


def safe_output(path):
    """Reject output paths inside supplied code and reference-data trees."""
    path = path.resolve()
    if path == ROOT or any(path.is_relative_to(ROOT / name) for name in
                          ('scientific_code', 'endpoint_controls', 'figure_scripts',
                           'integer_controls', 'provenance', 'tests', 'validation')):
        raise ValueError('Choose a fresh output directory, such as results/, '
                         'outside the supplied code and reference-data trees.')
    return path


def command_for(task, output, logs, plot_data, timeout=None, integer_data=None):
    """Construct commands without importing numerical dependencies."""
    python = sys.executable
    if task in SCIENTIFIC_TASKS:
        command = [python, str(ROOT / 'scientific_code' / 'run.py'), '--only', task,
                   '--output-dir', str(output / 'scientific'),
                   '--log-dir', str(logs / 'scientific' / task)]
        if timeout is not None:
            command += ['--timeout', str(timeout)]
        return command
    if task == 'endpoint_formulas':
        return [python, str(ROOT / 'endpoint_controls' / 'endpoints.py')]
    if task in ('endpoint_branches', 'endpoint_validation'):
        subtask = 'branches' if task == 'endpoint_branches' else 'validate'
        return [python, str(ROOT / 'endpoint_controls' / 'generate_branches.py'),
                subtask, '--output-dir', str(output / 'endpoint_controls')]
    if task == 'plot_product_branches':
        return [python, str(ROOT / 'figure_scripts' / 'plot_product_branches.py'),
                '--data-dir', str(plot_data),
                '--output', str(output / 'figure_scripts' / 'product_branches.pdf')]
    if task == 'integer_returns':
        return [python, str(ROOT / 'integer_controls' / 'integer_returns.py'),
                '--output-dir', str(output / 'integer_controls')]
    if task == 'integer_validation':
        return [python, str(ROOT / 'integer_controls' / 'independent_unscaled.py'),
                '--data-dir', str(integer_data or INTEGER_REFERENCE_DATA),
                '--output', str(output / 'integer_controls' / 'independent_unscaled_checks.json')]
    if task == 'plot_integer_return':
        return [python, str(ROOT / 'figure_scripts' / 'plot_integer_return.py'),
                '--data-dir', str(integer_data or INTEGER_REFERENCE_DATA),
                '--output', str(output / 'figure_scripts' / 'fold_return.pdf')]
    raise ValueError('Unknown task: '+task)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['quick', 'standard', 'full', 'endpoints', 'integers'],
                        default='quick', help='endpoints: endpoint formulas, branches, '
                        'checks and Figure 1; integers: returning branch, independent '
                        'checks and supplement figure; quick, standard and full select scientific tasks')
    parser.add_argument('--only', nargs='+', choices=TASKS,
                        help='run named tasks in the specified order')
    parser.add_argument('--list', action='store_true',
                        help='list selected tasks without numerical imports or execution')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results',
                        help='fresh output root (default: repository/results)')
    parser.add_argument('--log-dir', type=Path,
                        help='logs and summaries (default: OUTPUT/validation/MODE)')
    parser.add_argument('--plot-data-dir', type=Path,
                        help='explicit complete branch-data directory for Figure 1')
    parser.add_argument('--integer-data-dir', type=Path,
                        help='explicit data directory for integer verification and plotting')
    parser.add_argument('--timeout', type=float,
                        help='optional timeout in seconds for each task')
    args = parser.parse_args(argv)
    if sys.flags.optimize or os.environ.get('PYTHONOPTIMIZE'):
        parser.error('Run without -O/PYTHONOPTIMIZE: scientific checks require assertions.')
    if args.timeout is not None and args.timeout <= 0:
        parser.error('--timeout must be positive')
    selected = args.only or selection(args.mode)
    if args.list:
        for name in selected:
            suffix = ' [potentially long]' if name in SLOW else ''
            print(name + suffix)
        return 0
    if len(selected) != len(set(selected)):
        parser.error('--only must not repeat tasks')
    mode = 'selected' if args.only else args.mode
    try:
        output = safe_output(args.output_dir)
        logs = safe_output(args.log_dir or output / 'validation' / mode)
    except ValueError as exc:
        parser.error(str(exc))
    plot_data = args.plot_data_dir.resolve() if args.plot_data_dir else REFERENCE_DATA
    if ('endpoint_branches' in selected and 'plot_product_branches' in selected
            and args.plot_data_dir is None):
        if ('endpoint_validation' not in selected or
                not (selected.index('endpoint_branches') <
                     selected.index('endpoint_validation') <
                     selected.index('plot_product_branches'))):
            parser.error('Plotting freshly generated branches requires '
                         'endpoint_branches, endpoint_validation, plot_product_branches '
                         'in that order. Use --mode endpoints for the complete sequence.')
        plot_data = output / 'endpoint_controls'
    integer_data = (args.integer_data_dir.resolve() if args.integer_data_dir
                    else INTEGER_REFERENCE_DATA)
    if 'integer_returns' in selected and args.integer_data_dir is None:
        if ('integer_validation' in selected and
                selected.index('integer_validation') < selected.index('integer_returns')):
            parser.error('Fresh integer validation must follow integer_returns.')
        if ('plot_integer_return' in selected and
                ('integer_validation' not in selected or
                 not selected.index('integer_returns') < selected.index('integer_validation')
                     < selected.index('plot_integer_return'))):
            parser.error('Plotting fresh integer data requires integer_returns, '
                         'integer_validation, plot_integer_return in that order. '
                         'Use --mode integers for the complete sequence.')
        integer_data = output / 'integer_controls'
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    report = {'mode': mode, 'utc_started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'environment': environment(), 'tasks': [],
              'plot_data_source': ('fresh outputs' if plot_data == output / 'endpoint_controls'
                                   else 'supplied reference data' if plot_data == REFERENCE_DATA
                                   else 'explicit --plot-data-dir'),
              'integer_data_source': ('fresh outputs' if integer_data == output / 'integer_controls'
                                     else 'supplied reference data' if integer_data == INTEGER_REFERENCE_DATA
                                     else 'explicit --integer-data-dir'),
              'scope': 'Only listed tasks were executed. Supplied references are unchanged.'}
    (logs / 'environment.json').write_text(json.dumps(report['environment'], indent=2) + '\n')
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='entropy-products-mpl-') as cache:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=cache,
                   XDG_CACHE_HOME=cache)
        for task in selected:
            print(task, flush=True)
            tick = time.perf_counter()
            log = logs / (task + '.log')
            timed_out = False
            child_summary = logs / 'scientific' / task / 'summary.json'
            if task in SCIENTIFIC_TASKS and child_summary.is_file():
                child_summary.unlink()
            with log.open('w', encoding='utf-8') as stream:
                missing = [name for name in PLOT_INPUTS if not (plot_data / name).is_file()]
                integer_inputs = (['validation.json', 'rho5_four_node_branch.csv', 'rho5_four_node_branch_positive.csv']
                                  if task == 'plot_integer_return' else ['validation.json'])
                missing_integer = [name for name in integer_inputs
                                   if not (integer_data / name).is_file()]
                if task == 'plot_product_branches' and missing:
                    stream.write('Incomplete plot-data directory: ' + ', '.join(missing) + '\n')
                    rc = 2
                elif task in ('integer_validation', 'plot_integer_return') and missing_integer:
                    stream.write('Incomplete integer-data directory: ' + ', '.join(missing_integer) + '\n')
                    rc = 2
                else:
                    try:
                        # The scientific runner must time out its own numerical
                        # child; killing only the outer runner would orphan it.
                        outer_timeout = None if task in SCIENTIFIC_TASKS else args.timeout
                        result = subprocess.run(command_for(task, output, logs, plot_data,
                                                            args.timeout, integer_data),
                                                cwd=ROOT, env=env, stdout=stream,
                                                stderr=subprocess.STDOUT, timeout=outer_timeout)
                        rc = result.returncode
                    except subprocess.TimeoutExpired:
                        stream.write('\nRUNNER: per-task timeout exceeded.\n')
                        rc, timed_out = 124, True
            text = log.read_text(encoding='utf-8', errors='replace')
            if task in SCIENTIFIC_TASKS and child_summary.is_file():
                try:
                    child = json.loads(child_summary.read_text())
                    timed_out = any(row.get('timed_out', False) for row in child.get('tasks', []))
                except (ValueError, TypeError):
                    with log.open('a') as stream:
                        stream.write('\nRUNNER: invalid scientific task summary.\n')
                    rc = 1
            if task == 'endpoint_formulas' and rc == 0:
                try:
                    formulas = json.loads(text)
                    destination = output / 'endpoint_controls' / 'endpoints.json'
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(json.dumps(formulas, indent=2) + '\n')
                except (ValueError, OSError) as exc:
                    with log.open('a') as stream:
                        stream.write('\nRUNNER: endpoint output could not be saved: ' + str(exc) + '\n')
                    rc = 1
            failed_markers = len(re.findall(r'\[FAIL\]', text))
            passed = rc == 0 and failed_markers == 0
            report['tasks'].append({'task': task, 'exit_code': rc, 'passed': passed,
                                    'timed_out': timed_out, 'fail_markers': failed_markers,
                                    'seconds': round(time.perf_counter() - tick, 3),
                                    'log': log.name})
            artifacts = {'endpoint_formulas': 'endpoint_controls/endpoints.json',
                         'endpoint_branches': 'endpoint_controls/branches_summary.json',
                         'endpoint_validation': 'endpoint_controls/validation_summary.json',
                         'plot_product_branches': 'figure_scripts/product_branches.pdf',
                         'integer_returns': 'integer_controls/validation.json',
                         'integer_validation': 'integer_controls/independent_unscaled_checks.json',
                         'plot_integer_return': 'figure_scripts/fold_return.pdf'}
            if passed and task in artifacts:
                report['tasks'][-1]['output'] = artifacts[task]
            print('  ' + ('PASS' if passed else 'FAIL'), flush=True)
            if not passed:
                report['skipped'] = selected[len(report['tasks']):]
                break
    report['seconds'] = round(time.perf_counter() - start, 3)
    report['passed'] = all(row['passed'] for row in report['tasks'])
    (logs / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
