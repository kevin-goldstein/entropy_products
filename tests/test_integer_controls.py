"""Independent benchmarks and failure checks for the integer-return controls."""
from contextlib import redirect_stderr
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from endpoint_controls.endpoints import endpoint as general_endpoint
from integer_controls import integer_returns as controls
from integer_controls import independent_unscaled as independent
from integer_controls.output_paths import fresh_path


class IntegerBenchmarks(unittest.TestCase):
    def test_exact_integer_return_thresholds(self):
        # These rational thresholds come from the independent wall-angle
        # polynomials, not from fitting the continuation samples.
        for rho, side in [(5/4, 1), (7/2, -1)]:
            with self.subTest(rho=rho, side=side):
                point = controls.endpoint(rho, side)
                self.assertAlmostEqual(point['nu'], 4, places=12)
                self.assertLess(point['exit_error'], 1e-12)
        self.assertLess(controls.endpoint(1.1, 1)['nu'], 4)
        self.assertGreater(controls.endpoint(5, -1)['nu'], 4)

    def test_integer_endpoint_agrees_with_general_reflection_control(self):
        for rho in (1.1, 1.2, 5):
            for side in (-1, 1):
                with self.subTest(rho=rho, side=side):
                    a = controls.endpoint(rho, side)
                    b = general_endpoint(rho, 4, side)
                    self.assertAlmostEqual(a['nu'], b['nu'], places=11)
                    self.assertAlmostEqual(a['eta'], b['eta'], places=11)

    def test_finite_amplitude_integer_return_has_four_regular_nodes(self):
        reference = json.loads((ROOT / 'integer_controls/reference_data/validation.json').read_text())
        root = next(row for row in reversed(reference['fixed_integer_checks'])
                    if row['rho'] == 5)
        point = controls.integrate(4, 5, root['epsilon'], rtol=1e-12, full=True)
        controls.check_full_interval(point)
        self.assertEqual(point['nodes'], 4)
        self.assertAlmostEqual(point['eta'], 1.0715322525619, places=9)
        self.assertGreater(point['eta'], 1)

    def test_unscaled_step_limit_fails_instead_of_returning_partial_solution(self):
        with self.assertRaisesRegex(RuntimeError, 'inner tail'):
            independent.run(4, 5, -.6289756170824, max_steps=1)

    def test_bad_horizon_or_energy_cannot_pass_validation(self):
        good = {'eta': 1.07, 'nodes': 4, 'scalar_velocity': 0.,
                'max_energy_error': 1e-13}
        for field, value in [('nodes', 3), ('scalar_velocity', 1e-4),
                             ('max_energy_error', 1e-4), ('eta', float('nan'))]:
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                controls.check_full_interval(dict(good, **{field: value}))
        other = dict(good, inner_velocity=0.)
        with self.assertRaises(RuntimeError):
            independent.check_result(dict(other, max_energy_error=1e-4), good)

    def test_invalid_numeric_inputs_fail(self):
        for rho in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(rho=rho), self.assertRaises(ValueError):
                controls.endpoint(rho, 1)
        for side in (0, 2, .5, True):
            with self.subTest(side=side), self.assertRaises(ValueError):
                controls.endpoint(5, side)
        with self.assertRaises(ValueError):
            controls.integrate(4, 5, float('nan'))
        with self.assertRaises(ValueError):
            independent.run(4, 5, -.6, tol=-1)


class IntegerOutputChecks(unittest.TestCase):
    def test_distributed_files_and_input_records_are_protected(self):
        protected = ['integer_controls', 'integer_controls/reference_data',
                     'integer_controls/plot_integer_return.py',
                     'figure_scripts/figures/fold_return.pdf',
                     'validation/integration/new.json', 'scientific_code/data']
        for path in protected:
            with self.subTest(path=path), self.assertRaises(ValueError):
                fresh_path(ROOT / path)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'validation.json'
            source.write_text('{}')
            with self.assertRaises(ValueError):
                fresh_path(source, inputs=[source])
            self.assertEqual(fresh_path(Path(temp) / 'fresh.json'), (Path(temp) / 'fresh.json').resolve())

    def test_standalone_scripts_reject_reference_outputs_before_computing(self):
        original = (ROOT / 'integer_controls/reference_data/validation.json').read_bytes()
        for action in (
            lambda: controls.main(['--output-dir', str(ROOT / 'integer_controls/reference_data')]),
            lambda: independent.main(['--output', str(ROOT / 'integer_controls/reference_data/validation.json')]),
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                action()
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(original, (ROOT / 'integer_controls/reference_data/validation.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
