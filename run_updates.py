#!/usr/bin/env python3
"""Reproduce the endpoint additions in an isolated output workspace.

Quick mode redraws the saved numerical results and recomputes the GM audit.
Full mode first reruns the interior, exterior, and cold-family calculations.
Neither mode modifies the distributed reference tree.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DEPENDENCIES = ('numpy', 'scipy', 'mpmath', 'matplotlib')


class RunError(RuntimeError):
    """A reproducibility run failed or would overwrite existing results."""


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def source_hashes(directory):
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob('*'))
        if path.is_file() and not any(
            part in ('__pycache__', 'mpl-cache', '.DS_Store')
            for part in path.relative_to(directory).parts
        )
    }


def environment_record():
    versions = {}
    for package in DEPENDENCIES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        'python': sys.version,
        'executable': sys.executable,
        'platform': platform.platform(),
        'dependencies': versions,
        'optimized_python': bool(sys.flags.optimize),
    }


def prepare_output(root, output):
    root, output = root.resolve(), output.resolve()
    # Inside the distribution, only results/ is an allowed output destination.
    allowed_results = output == root / 'results' or root / 'results' in output.parents
    if output == root or (root in output.parents and not allowed_results):
        raise RunError('Choose an output directory under results/ or outside the release directory.')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise RunError(
            f'Output directory is not empty: {output}. '
            'Choose a new --output-dir to keep runs and provenance separate.'
        )
    output.mkdir(parents=True, exist_ok=True)
    return output


def regenerate_matching_summary(validation):
    """Keep the convenience CSV synchronized with the matching JSON records."""
    fields = ['case', 'parameter', 'alpha', 'phi_plus', 'eta', 'turn_tau',
              'matching_residual', 'energy_residual_max']
    with (validation / 'interior/matched_branches.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in ('deficit', 'excess'):
            doc = json.loads((validation / 'interior' / f'{case}_matching.json').read_text())
            writer.writerow({key: doc['convergence'][-1][key] for key in fields})


def execute(mode, output_dir, *, root=ROOT, run=None):
    if sys.flags.optimize:
        raise RunError('Run with ordinary Python; -O and -OO are not supported.')
    if mode not in ('quick', 'full'):
        raise RunError(f'Unknown mode: {mode}')
    run = subprocess.run if run is None else run
    reference = root.resolve() / 'endpoint_validation'
    if not (reference / 'reproduce.py').is_file():
        raise RunError(f'Missing reference tree: {reference}')
    before = source_hashes(reference)
    output = prepare_output(root, Path(output_dir))
    started = time.perf_counter()
    report = {
        'mode': mode,
        'started_utc': timestamp(),
        'status': 'running',
        'environment': environment_record(),
        'reference_sha256': before,
        'phases': [],
        'notes': [
            'All calculations run on a copy of endpoint_validation/.',
            'Quick mode uses supplied ODE data; it is not an independent ODE rerun.',
            'Full mode reruns the fixed examples, including the convergence checks.',
            'The cold-family script retains its documented fixed high-precision seed.',
            'matched_branches.csv is regenerated from the matching JSON records.',
        ],
    }
    report_path = output / 'run_report.json'

    def checkpoint():
        report['elapsed_seconds'] = time.perf_counter() - started
        report_path.write_text(json.dumps(report, indent=2) + '\n')

    def phase(name, operation, command=None):
        row = {'name': name, 'started_utc': timestamp(), 'status': 'running'}
        if command is not None:
            row['command'] = list(map(str, command))
        report['phases'].append(row)
        checkpoint()
        begin = time.perf_counter()
        try:
            operation()
        except Exception as exc:
            row.update(status='failed', exit_status=getattr(exc, 'returncode', 1), error=str(exc))
            raise
        else:
            row.update(status='passed', exit_status=0)
        finally:
            row['seconds'] = time.perf_counter() - begin
            checkpoint()

    environment = os.environ.copy()
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    environment['MPLCONFIGDIR'] = str(output / 'mpl-cache')
    environment.setdefault('ENTROPY_PRODUCTS_ROOT', str(ROOT))  # shared figure typography

    def subprocess_phase(name, command, expected):
        def operation():
            # A copied reference output must not masquerade as a fresh result.
            for path in expected:
                if path.is_file():
                    path.unlink()
            log_path = output / 'logs' / f'{name}.log'
            log_path.parent.mkdir(exist_ok=True)
            with log_path.open('w') as log:
                result = run(list(map(str, command)), cwd=output, env=environment,
                             stdout=log, stderr=subprocess.STDOUT, check=False)
            if result.returncode:
                raise subprocess.CalledProcessError(result.returncode, command)
            missing = [str(path.relative_to(output)) for path in expected if not path.is_file()]
            if missing:
                raise RunError(f'{name} did not produce required files: {", ".join(missing)}')
        phase(name, operation, command)

    try:
        validation = output / 'endpoint_validation'
        phase('copy_reference', lambda: shutil.copytree(
            reference, validation,
            ignore=shutil.ignore_patterns('__pycache__', 'mpl-cache', '.DS_Store')))
        figures = output / 'figures'
        extra = ['--plot-only'] if mode == 'quick' else []
        subprocess_phase('endpoint_validation',
                         [sys.executable, validation / 'reproduce.py', *extra],
                         [figures / 'endpoint_scaling.pdf'])
        phase('matching_summary', lambda: regenerate_matching_summary(validation))
        subprocess_phase('cold_family',
                         [sys.executable, validation / 'cold_family/reproduce.py', *extra],
                         [figures / 'cold_family.pdf'])
        gm = validation / 'gm_endpoint'
        subprocess_phase('gm_endpoint',
                         [sys.executable, gm / 'audit_gm_scaling.py', '--plot',
                          '--validation-dir', validation, '--output-dir', gm],
                         [gm / 'gm_scaling_audit.json', gm / 'temperature_scales.pdf'])
        phase('collect_temperature_figure', lambda: shutil.copy2(
            gm / 'temperature_scales.pdf', figures / 'temperature_scales.pdf'))
        if source_hashes(reference) != before:
            raise RunError('The distributed reference tree changed during this run.')
        report['reference_unchanged'] = True
        report['generated_figures'] = [str(p.relative_to(output)) for p in sorted(figures.glob('*.pdf'))]
        report['status'] = 'passed'
        return output
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        report['reference_unchanged'] = source_hashes(reference) == before
        raise
    finally:
        report['finished_utc'] = timestamp()
        checkpoint()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=('quick', 'full'), default='quick')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/updates',
                        help='Fresh output directory (default: release-root/results/updates).')
    parser.add_argument('--list', action='store_true', help='List the two modes without writing files.')
    args = parser.parse_args(argv)
    if sys.flags.optimize:
        parser.error('Run with ordinary Python; -O and -OO are not supported.')
    if args.list:
        print('quick (default): redraw endpoint/cold figures and recompute the GM observable audit.')
        print('full: rerun interior matching, exterior refinements, and the cold family, then the GM audit.')
        print('Both use a fresh copied workspace and write three PDFs plus run_report.json.')
        return 0
    try:
        output = execute(args.mode, args.output_dir)
    except (RunError, OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        print(f'Update reproduction failed: {exc}', file=sys.stderr)
        return 1
    print(f'Completed {args.mode} reproduction: {output}')
    print(f'Report: {output / "run_report.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
