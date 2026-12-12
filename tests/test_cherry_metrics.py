"""Photo-level and group-level recall must differ when one leaf has many views."""

import unittest
import torch
from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.cherry import cherry_metrics


class CherryMetricsTests(unittest.TestCase):
    def test_group_recall_does_not_count_repeated_views_as_new_subjects(self):
        names=list(COURSEWORK_CLASS_NAMES);c=names.index('Cherry___Powdery_mildew');other=names.index('Apple___healthy')
        p=torch.zeros(5,39);p[:3,c]=1;p[3,other]=1;p[4,c]=1
        y=torch.tensor([c,c,c,c,other]);meta={'class_names':names,'group_ids':[7,7,7,8,9]}
        m=cherry_metrics(p,y,torch.tensor([0.,0.,0.,3.,4.]),list(range(5)),meta)
        self.assertEqual(m['support'],4);self.assertEqual(m['groups'],2)
        self.assertEqual(m['recall'],.75);self.assertEqual(m['mean_group_recall'],.5)
        self.assertEqual(m['precision'],.75)  # Includes the false Cherry prediction on another class.
        self.assertEqual(m['high_probability_errors'],1)
        self.assertEqual(m['cross_entropy'],.75)


if __name__=='__main__':unittest.main()
