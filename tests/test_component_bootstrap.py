"""Paired component resampling must preserve equality of identical predictions."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts.report_phase5 import group_bootstrap


class ComponentBootstrapTests(unittest.TestCase):
    def test_identical_predictions_have_zero_paired_difference_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'development_evaluation').mkdir()
            p=torch.zeros(4,39);p[0,0]=1;p[1,0]=1;p[2,1]=1;p[3,1]=1
            saved={'probabilities':p,'targets':torch.tensor([0,0,1,1])}
            for name in ('baseline_seed42','identical'):
                torch.save(saved,root/'development_evaluation'/f'{name}_clean_predictions.pt')
            metadata={'splits':{'validation':[0,1,2,3]},'group_ids':[7,7,8,8]}
            with patch('scripts.report_phase5.ROOT',root):
                result=group_bootstrap(root,{'baseline_seed42':{},'identical':{}},metadata)
            self.assertEqual(result['audited_validation_components'],2)
            self.assertEqual(result['metrics']['baseline_seed42']['accuracy'],{'lower':1.,'upper':1.})
            for interval in result['paired_differences']['identical_minus_baseline'].values():
                self.assertEqual(interval,{'lower':0.,'upper':0.})


if __name__=='__main__':unittest.main()
