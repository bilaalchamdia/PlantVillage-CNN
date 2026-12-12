"""Partial-class provenance slices explicitly retain their missing-class limits."""

import unittest
import torch

from scripts.evaluate_phase5 import cohort_metrics
from plant_disease_cnn.research.training import TrainingConfig


class Phase5EvaluationTests(unittest.TestCase):
    def test_partial_cohort_is_not_presented_as_a_complete_class_benchmark(self):
        p=torch.zeros(3,39);p[0,0]=1;p[1,1]=1;p[2,2]=1
        y=torch.tensor([0,1,2]);nll=torch.tensor([.1,.2,.3])
        result=cohort_metrics(p,y,nll,[0,1])
        self.assertEqual(result['classes_with_support'],2)
        self.assertEqual(result['supported_class_macro_f1'],1.)
        self.assertAlmostEqual(result['macro_f1'],2/39)
        self.assertEqual(sum(r['recall_undefined'] for r in result['per_class']),37)
        self.assertAlmostEqual(result['loss'],.15,places=6)

    def test_empty_cohort_is_explicitly_undefined(self):
        result=cohort_metrics(torch.zeros(0,39),torch.tensor([],dtype=torch.long),torch.tensor([]),[])
        self.assertTrue(result['undefined']);self.assertEqual(result['total'],0)

    def test_noise_policy_is_explicit_and_validated(self):
        self.assertEqual(TrainingConfig().augmentation_policy,'mixed')
        self.assertEqual(TrainingConfig(augmentation=True,augmentation_policy='noise_only').augmentation_policy,'noise_only')
        with self.assertRaises(ValueError):TrainingConfig(augmentation_policy='unrecorded-transform')


if __name__=='__main__':unittest.main()
