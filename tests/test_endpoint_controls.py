"""Exact benchmarks and reference-preserving endpoint integration checks."""
import hashlib
from contextlib import redirect_stderr
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from endpoint_controls import endpoints, generate_branches


class EndpointBenchmarks(unittest.TestCase):
    def test_toda_limits(self):
        for rho,n in [(1,1),(3,1),(1,2),(1.5,3),(1.8,5)]:
            for side in (-1,1):
                with self.subTest(rho=rho,n=n,side=side):
                    point=endpoints.endpoint(rho,n,side)
                    self.assertAlmostEqual(point['nu'],n,places=11)
                    self.assertAlmostEqual(point['eta'],1,places=11)
                    self.assertLess(point['impulse_error'],1e-12)

    def test_reflections_agree_with_two_node_closed_forms(self):
        for rho in (.1,1,1.5,2,3,10,1000):
            for side in (-1,1):
                with self.subTest(rho=rho,side=side):
                    point=endpoints.endpoint(rho,2,side)
                    s,eta=endpoints.two_node_closed(rho,side)
                    self.assertAlmostEqual(point['s'],s,places=11)
                    self.assertAlmostEqual(point['eta'],eta,places=11)
        self.assertAlmostEqual(endpoints.two_node_closed(3,1)[1],math.sqrt(2),places=14)

    def test_symmetric_product_and_folding_branch_endpoint(self):
        nu,eta=endpoints.symmetric_endpoint(3)
        self.assertAlmostEqual(nu,(math.sqrt(25+16*math.sqrt(2))-1)/2,places=13)
        self.assertAlmostEqual(eta,0.9636697689,places=8)
        point=endpoints.endpoint(3,4,-1)
        self.assertAlmostEqual(point['nu'],3.9144766742,places=9)
        self.assertAlmostEqual(point['eta'],1.1252275052,places=9)

    def test_invalid_parameters_fail(self):
        for n in (0,-1,2.5,True,float('nan')):
            with self.subTest(n=n),self.assertRaises(ValueError):
                endpoints.symmetric_endpoint(n)
        for rho in (0,-1,float('nan'),float('inf'),True):
            with self.subTest(rho=rho),self.assertRaises(ValueError):
                endpoints.endpoint(rho,2)
            with self.subTest(rho=rho),self.assertRaises(ValueError):
                endpoints.two_node_closed(rho,1)
        for side in (0,2,.5,True):
            with self.subTest(side=side),self.assertRaises(ValueError):
                endpoints.endpoint(2,2,side)
            with self.subTest(side=side),self.assertRaises(ValueError):
                endpoints.two_node_closed(2,side)


class OutputAndFailureChecks(unittest.TestCase):
    def test_fresh_output_and_reference_integrity(self):
        source=ROOT/'endpoint_controls'
        protected=[p for sub in ('inputs','reference_data') for p in (source/sub).glob('*') if p.is_file()]
        before={p:hashlib.sha256(p.read_bytes()).digest() for p in protected}
        sample={'epsilon':-.1,'nu':3.9,'eta':.999,'energy_error':1e-13,'residual':1e-14}
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'nested'/'fresh'
            def fake_branches(target):
                self.assertEqual(target,out.resolve())
                generate_branches.write_csv(target,'branch.csv',[sample])
                return {'branch.csv':[sample]}
            with patch.object(generate_branches,'branches',side_effect=fake_branches):
                self.assertEqual(generate_branches.main(['branches','--output-dir',str(out)]),0)
            self.assertTrue((out/'branch.csv').is_file())
            self.assertTrue((out/'summary.json').is_file())
            self.assertTrue((out/'branches_summary.json').is_file())
        self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).digest() for p in protected})

    def test_source_tree_output_rejected(self):
        for location in ('reference_data','inputs',''):
            with self.subTest(location=location),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as raised:
                generate_branches.main(['branches','--output-dir',str(ROOT/'endpoint_controls'/location)])
            self.assertEqual(raised.exception.code,2)

    def test_optimized_environment_rejected(self):
        with patch.dict(os.environ,{'PYTHONOPTIMIZE':'1'}),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as raised:
            generate_branches.main(['validate'])
        self.assertEqual(raised.exception.code,2)

    def test_large_matching_error_is_not_accepted(self):
        row={'nodes':4,'eta':1.03,'energy_error':1e-13,'residual':1e-4}
        with self.assertRaisesRegex(RuntimeError,'Horizon matching'):
            generate_branches.checked_solution(row,4)
        row.update(residual=1e-14,energy_error=1e-4)
        with self.assertRaisesRegex(RuntimeError,'Energy constraint'):
            generate_branches.checked_solution(row,4)


if __name__=='__main__':
    unittest.main()
