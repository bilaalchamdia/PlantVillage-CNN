"""Changing a split must not smuggle newly trained images into paired evaluation."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from scripts.compare_common_unseen import compare


class CommonUnseenTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        c=COURSEWORK_CLASS_NAMES.index('Cherry___Powdery_mildew')
        self.a={'labels':[0,c,c,0],'group_ids':[0,1,2,3],'records':[{'id':i} for i in range(4)],
            'class_names':list(COURSEWORK_CLASS_NAMES),'dataset_revision':'fixture','preprocessing':{},
            'splits':{'train':[0],'validation':[1,2,3]}}
        self.b=copy.deepcopy(self.a);self.b['splits']={'train':[2],'validation':[0,1,3]}
        for name,m in [('A',self.a),('E',self.b)]:
            rows=m['splits']['validation'];y=torch.tensor([m['labels'][i] for i in rows]);p=torch.zeros(len(rows),39)
            p[torch.arange(len(rows)),y]=1
            torch.save({'row_ids':rows,'targets':y,'probabilities':p,'nll':torch.zeros(len(rows)),
                        'manifest_sha256':name},self.root/f'{name}.pt')

    def execute(self):
        with patch('scripts.compare_common_unseen.inspect_manifest',side_effect=[(self.a,'A'),(self.b,'E')]):
            return compare(Path('A'),self.root/'A.pt',Path('E'),self.root/'E.pt')

    def test_only_shared_validation_rows_and_groups_are_scored(self):
        result=self.execute()
        self.assertEqual(result['row_ids'],[1,3])
        self.assertEqual(result['models']['right']['cherry']['support'],1)
        self.assertEqual(result['models']['right']['cherry']['recall'],1.)

    def test_a_known_training_relative_is_rejected(self):
        self.a['group_ids'][1]=0;self.b['group_ids'][1]=0
        with self.assertRaisesRegex(ValueError,'Known training group'):self.execute()

    def test_prediction_labels_must_match_the_provenance(self):
        path=self.root/'E.pt';saved=torch.load(path,weights_only=True);saved['targets'][0]=3;torch.save(saved,path)
        with self.assertRaisesRegex(ValueError,'labels differ'):self.execute()


if __name__=='__main__':unittest.main()
