"""Filesystem and orchestration checks for the isolated endpoint-update runner."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'run_updates.py'
spec = importlib.util.spec_from_file_location('run_updates', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class UpdateRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'release'
        self.reference = self.root / 'endpoint_validation'
        (self.reference / 'interior').mkdir(parents=True)
        (self.reference / 'reproduce.py').write_text('# reference entry point\n')
        (self.reference / 'reference.csv').write_text('reference data\n')
        for case in ('deficit', 'excess'):
            row = dict(case=case, parameter='1.234', alpha='2.345', phi_plus='.2',
                       eta='.999', turn_tau='.3', matching_residual='1e-30',
                       energy_residual_max='1e-35')
            (self.reference / 'interior' / f'{case}_matching.json').write_text(
                json.dumps({'convergence': [row]}))
        self.output = self.root / 'results/test'
        self.commands = []

    def fake_run(self, command, **kwargs):
        self.commands.append(command)
        workspace = Path(kwargs['cwd'])
        entrypoint = Path(command[1])
        self.assertTrue(workspace in entrypoint.parents)
        self.assertFalse(self.reference in entrypoint.parents)
        # Simulate normal scientific scripts replacing outputs in their own tree.
        (workspace / 'endpoint_validation/reference.csv').write_text('new computed data\n')
        figures = workspace / 'figures'
        figures.mkdir(exist_ok=True)
        if entrypoint.name == 'audit_gm_scaling.py':
            entrypoint.parent.mkdir(parents=True, exist_ok=True)
            (entrypoint.parent / 'temperature_scales.pdf').write_bytes(b'%PDF-temperature')
            (entrypoint.parent / 'gm_scaling_audit.json').write_text('{}\n')
        elif entrypoint.parent.name == 'cold_family':
            (figures / 'cold_family.pdf').write_bytes(b'%PDF-cold')
        else:
            (figures / 'endpoint_scaling.pdf').write_bytes(b'%PDF-endpoint')
        return subprocess.CompletedProcess(command, 0)

    def test_quick_copies_reference_and_preserves_source(self):
        before = runner.source_hashes(self.reference)
        runner.execute('quick', self.output, root=self.root, run=self.fake_run)
        self.assertEqual(runner.source_hashes(self.reference), before)
        self.assertEqual((self.reference / 'reference.csv').read_text(), 'reference data\n')
        self.assertEqual((self.output / 'endpoint_validation/reference.csv').read_text(),
                         'new computed data\n')
        self.assertEqual(len(self.commands), 3)
        self.assertIn('--plot-only', self.commands[0])
        self.assertIn('--plot-only', self.commands[1])
        self.assertEqual(Path(self.commands[1][1]).parent.name, 'cold_family')
        self.assertEqual(Path(self.commands[2][1]).name, 'audit_gm_scaling.py')
        self.assertIn('--plot', self.commands[2])
        self.assertIn('--validation-dir', self.commands[2])
        self.assertEqual((self.output / 'figures/temperature_scales.pdf').read_bytes(),
                         b'%PDF-temperature')
        summary = self.output / 'endpoint_validation/interior/matched_branches.csv'
        self.assertIn('deficit,1.234', summary.read_text())
        report = json.loads((self.output / 'run_report.json').read_text())
        self.assertEqual(report['status'], 'passed')
        self.assertTrue(report['reference_unchanged'])
        self.assertTrue(all(p['exit_status'] == 0 for p in report['phases']))
        self.assertEqual([p['name'] for p in report['phases']],
                         ['copy_reference', 'endpoint_validation', 'matching_summary',
                          'cold_family', 'gm_endpoint', 'collect_temperature_figure'])

    def test_refuses_nonempty_output_without_writing(self):
        self.output.mkdir(parents=True)
        marker = self.output / 'keep.txt'
        marker.write_text('keep\n')
        with self.assertRaisesRegex(runner.RunError, 'Choose a new --output-dir'):
            runner.execute('quick', self.output, root=self.root, run=self.fake_run)
        self.assertEqual(list(self.output.iterdir()), [marker])
        self.assertEqual(marker.read_text(), 'keep\n')
        self.assertEqual(self.commands, [])

    def test_full_invokes_computation_not_plot_only(self):
        runner.execute('full', self.output, root=self.root, run=self.fake_run)
        self.assertNotIn('--plot-only', self.commands[0])
        self.assertNotIn('--plot-only', self.commands[1])

    def test_failure_is_recorded_and_later_phases_do_not_run(self):
        def fail(command, **kwargs):
            self.commands.append(command)
            return subprocess.CompletedProcess(command, 7)
        with self.assertRaises(subprocess.CalledProcessError):
            runner.execute('quick', self.output, root=self.root, run=fail)
        report = json.loads((self.output / 'run_report.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['phases'][-1]['exit_status'], 7)
        self.assertTrue(report['reference_unchanged'])
        self.assertEqual(len(self.commands), 1)

    def test_output_cannot_be_inside_reference_tree(self):
        with self.assertRaisesRegex(runner.RunError, 'under results/'):
            runner.execute('quick', self.reference / 'bad-output',
                           root=self.root, run=self.fake_run)
        self.assertFalse((self.reference / 'bad-output').exists())

    def test_optimized_python_is_rejected_even_for_list(self):
        result = subprocess.run([sys.executable, '-O', str(SCRIPT), '--list'],
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('-O and -OO are not supported', result.stderr)


if __name__ == '__main__':
    unittest.main()
