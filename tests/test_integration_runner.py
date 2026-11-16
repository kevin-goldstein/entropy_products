"""Integration checks for routing, listing and failures without long science runs."""
import importlib.util
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('integrated_runner', ROOT / 'run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class IntegrationRunnerTests(unittest.TestCase):
    def setUp(self):
        environment = patch.object(runner, 'environment', return_value={'test_environment': True})
        environment.start()
        self.addCleanup(environment.stop)

    def test_full_listing_without_site_packages_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-S', str(ROOT / 'run.py'),
                                     '--mode', 'full', '--list'], cwd=directory,
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        names = [line.split()[0] for line in result.stdout.splitlines()]
        self.assertEqual(len(names), 38)
        self.assertEqual(set(names), set(runner.TASKS))

    def test_endpoints_mode_includes_producers_before_plot(self):
        self.assertEqual(runner.selection('endpoints'),
                         ['endpoint_formulas', 'endpoint_branches',
                          'endpoint_validation', 'plot_product_branches'])

    def test_integer_listing_from_another_directory_without_site_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-S', str(ROOT / 'run.py'),
                                     '--mode', 'integers', '--list'], cwd=directory,
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(),
                         ['integer_returns', 'integer_validation', 'plot_integer_return'])

    def test_scientific_command_uses_scientific_runner_and_custom_outputs(self):
        output, logs = Path('/tmp/example-fresh'), Path('/tmp/example-logs')
        command = runner.command_for('quartic', output, logs, runner.REFERENCE_DATA)
        self.assertEqual(Path(command[1]), ROOT / 'scientific_code' / 'run.py')
        self.assertEqual(command[command.index('--output-dir') + 1], str(output / 'scientific'))
        self.assertEqual(command[command.index('--log-dir') + 1], str(logs / 'scientific/quartic'))

    def test_scientific_timeout_is_forwarded_to_the_child_owner(self):
        command = runner.command_for('quartic', Path('/tmp/fresh'), Path('/tmp/logs'),
                                     runner.REFERENCE_DATA, timeout=0.5)
        self.assertEqual(command[-2:], ['--timeout', '0.5'])

    def test_reference_trees_cannot_be_output_directories(self):
        for path in [ROOT, ROOT / 'scientific_code/results',
                     ROOT / 'endpoint_controls/reference_data', ROOT / 'figure_scripts/figures',
                     ROOT / 'integer_controls/reference_data', ROOT / 'validation/integration']:
            with self.subTest(path=path), self.assertRaises(ValueError):
                runner.safe_output(path)

    def test_failure_stops_following_tasks_and_records_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(runner.subprocess, 'run', return_value=subprocess.CompletedProcess([], 7)) as mocked:
                status = runner.main(['--only', 'endpoint_branches', 'endpoint_validation',
                                      '--output-dir', str(out)])
            report = json.loads((out / 'validation/selected/summary.json').read_text())
            self.assertEqual(status, 1)
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(report['tasks'][0]['exit_code'], 7)
            self.assertEqual(report['skipped'], ['endpoint_validation'])

    def test_formulas_are_saved_beneath_custom_output(self):
        def execute(command, **kwargs):
            kwargs['stdout'].write('[{"eta": 1.0}]\n')
            return subprocess.CompletedProcess(command, 0)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(runner.subprocess, 'run', side_effect=execute):
                status = runner.main(['--only', 'endpoint_formulas', '--output-dir', str(out)])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads((out / 'endpoint_controls/endpoints.json').read_text()),
                             [{'eta': 1.0}])

    def test_missing_fresh_validation_is_an_error_before_plot(self):
        with tempfile.TemporaryDirectory() as directory:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                runner.main(['--only', 'endpoint_branches', 'plot_product_branches',
                             '--output-dir', directory])
        self.assertEqual(error.exception.code, 2)

    def test_integer_fresh_data_requires_generation_and_validation_order(self):
        for tasks in (['integer_returns', 'plot_integer_return'],
                      ['integer_validation', 'integer_returns'],
                      ['integer_returns', 'plot_integer_return', 'integer_validation']):
            with tempfile.TemporaryDirectory() as directory:
                with self.subTest(tasks=tasks), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    runner.main(['--only'] + tasks + ['--output-dir', directory])
            self.assertEqual(error.exception.code, 2)

    def test_integer_workflow_consumes_fresh_data_and_stops_after_failed_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            calls = []
            def execute(command, **kwargs):
                calls.append(command)
                if 'integer_returns.py' in command[1]:
                    records = output / 'integer_controls'
                    records.mkdir()
                    (records / 'validation.json').write_text('{}')
                    return subprocess.CompletedProcess(command, 0)
                self.assertEqual(command[command.index('--data-dir') + 1],
                                 str(output / 'integer_controls'))
                return subprocess.CompletedProcess(command, 1)
            with patch.object(runner.subprocess, 'run', side_effect=execute):
                status = runner.main(['--mode', 'integers', '--output-dir', directory])
            report = json.loads((output / 'validation/integers/summary.json').read_text())
            self.assertEqual(status, 1)
            self.assertEqual(len(calls), 2)
            self.assertEqual(report['integer_data_source'], 'fresh outputs')
            self.assertEqual(report['skipped'], ['plot_integer_return'])

    def test_missing_integer_inputs_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner.subprocess, 'run') as execute:
                status = runner.main(['--only', 'integer_validation', '--output-dir', directory,
                                      '--integer-data-dir', str(Path(directory) / 'missing')])
            self.assertEqual(status, 1)
            execute.assert_not_called()

    def test_incomplete_explicit_plot_data_fails_without_running_plotter(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(runner.subprocess, 'run') as mocked:
                status = runner.main(['--only', 'plot_product_branches', '--output-dir', str(out),
                                      '--plot-data-dir', str(out / 'missing')])
            self.assertEqual(status, 1)
            mocked.assert_not_called()

    def test_timeout_is_recorded_as_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            error = subprocess.TimeoutExpired(['endpoint_formulas'], 0.01)
            with patch.object(runner.subprocess, 'run', side_effect=error):
                status = runner.main(['--only', 'endpoint_formulas', '--output-dir', str(out),
                                      '--timeout', '.01'])
            report = json.loads((out / 'validation/selected/summary.json').read_text())
            self.assertEqual(status, 1)
            self.assertTrue(report['tasks'][0]['timed_out'])
            self.assertEqual(report['tasks'][0]['exit_code'], 124)


if __name__ == '__main__':
    unittest.main()
