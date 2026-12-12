"""Analytic exposure caps preserve class mass and distinguish expectation/tails."""

import math
import unittest

from scripts.phase6_sampler_feasibility import binomial_tail,capped_uniform


class SamplerFeasibilityTests(unittest.TestCase):
    def test_cap_one_recovers_current_within_class_sampling(self):
        counts=[22,22,1,1,1,1,1]
        for q,n in zip(capped_uniform(counts,1),counts):self.assertAlmostEqual(q,n/49)

    def test_cap_three_normalises_without_over_repeating_singletons_in_expectation(self):
        counts=[22,22,1,1,1,1,1];q=capped_uniform(counts,3)
        self.assertAlmostEqual(sum(q),1)
        self.assertAlmostEqual(q[0],17/49)
        self.assertAlmostEqual(q[-1],3/49)
        self.assertTrue(all(fraction<=3*n/49+1e-12 for fraction,n in zip(q,counts)))
        # Unnormalised per-image weights must still sum to sqrt(class size).
        self.assertAlmostEqual(sum(n*math.sqrt(49)*fraction/n for fraction,n in zip(q,counts)),math.sqrt(49))

    def test_uniform_limit_and_infeasible_cap(self):
        self.assertTrue(all(abs(q-1/7)<1e-12 for q in capped_uniform([22,22,1,1,1,1,1],7)))
        with self.assertRaises(ValueError):capped_uniform([22,1],.9)

    def test_expected_cap_is_not_a_hard_limit(self):
        self.assertAlmostEqual(binomial_tail(4,.5,2),5/16)
        self.assertGreater(binomial_tail(22186,11.1441737068/22186,16),0)


if __name__=='__main__':unittest.main()
