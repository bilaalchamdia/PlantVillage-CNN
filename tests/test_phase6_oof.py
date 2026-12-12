"""OOF safeguards: final weights, unique held groups and positive-only scope."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.cherry import cherry_metrics
from plant_disease_cnn.research.metrics import classification_metrics
from scripts import report_phase6


class Phase6OOFTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name);self.phase6=self.root/'phase6';self.phase6.mkdir()
        self.anchor_root=self.root/'A';self.anchor_root.mkdir()
        names=list(COURSEWORK_CLASS_NAMES);label=names.index('Cherry___Powdery_mildew')
        # Thirteen photos represent eleven groups; group zero has three views.
        groups=[0,0,0,*range(1,11),20,21];labels=[label]*13+[0,0]
        lineage=self.root/'lineage.json'
        lineage.write_text(json.dumps({'records':[{'author_leaf_ids':[f'Cherry:::leaf{g}']} for g in groups]}))
        self.anchor={'class_names':names,'labels':labels,'group_ids':groups,
            'splits':{'train':list(range(15)),'validation':[]},
            'provenance':{'lineage':{'path':str(lineage)}}}
        self.manifests={str(self.anchor_root/'cache'):(self.anchor,'anchor')}
        self.folds=[]
        for fold,held in enumerate(({0,1,2},{3,4,5,6},{7,8,9,10})):
            validation=[row for row,g in enumerate(groups) if g in held or g>=20]
            train=[row for row,g in enumerate(groups) if g not in held and g<20]
            m={**self.anchor,'splits':{'train':train,'validation':validation}}
            digest=f'fold{fold}';cache=self.phase6/'cv'/f'fold{fold}'/'cache'
            self.manifests[str(cache)]=(m,digest);self.folds.append(m)
            directory=self.phase6/f'cv_fold{fold}_evaluation';directory.mkdir()
            p=torch.zeros(len(validation),39);y=torch.tensor([labels[row] for row in validation]);nll=torch.zeros(len(validation))
            for pos,row in enumerate(validation):
                predicted=0 if groups[row]==0 else labels[row]
                if row==14:predicted=label  # Negative Cherry prediction affects full-fold precision.
                p[pos,predicted]=1
                if predicted!=labels[row]:nll[pos]=8
            metrics=classification_metrics(p,y);metrics['loss']=float(nll.mean())
            c=cherry_metrics(p,y,nll,validation,m,metrics)
            record={'selected_epoch':15,'scored_checkpoint_kind':'last','training_duration_seconds':300.,
                'conditions':{'clean':metrics},'cherry_conditions':{'clean':c},
                'cherry_training':{'recall':1.,'cross_entropy':.01}}
            (directory/'metrics.json').write_text(json.dumps({'models':{f'cv_fold{fold}':record}}))
            torch.save({'manifest_sha256':digest,'row_ids':validation,'probabilities':p,'targets':y,'nll':nll},
                       directory/f'cv_fold{fold}_clean_predictions.pt')
        self.output=self.root/'report';self.output.mkdir()

    def aggregate(self):
        with patch.object(report_phase6,'ROOT',self.phase6),patch.object(report_phase6,'A_ROOT',self.anchor_root),\
             patch.object(report_phase6,'inspect_manifest',side_effect=lambda path:self.manifests[str(path)]):
            return report_phase6.oof(self.output)

    def test_photographs_are_not_independent_groups_or_full_class_precision(self):
        result=self.aggregate()
        self.assertEqual(result['images'],13)
        self.assertEqual(result['author_source_groups'],11)
        self.assertAlmostEqual(result['image_recall'],10/13,places=6)
        self.assertAlmostEqual(result['mean_group_recall'],10/11,places=6)
        self.assertIsNone(result['pooled_precision_f1'])
        self.assertLess(result['folds'][0]['precision'],1)  # Full validation includes false positives.

    def test_validation_selected_checkpoint_is_rejected(self):
        path=self.phase6/'cv_fold0_evaluation/metrics.json';payload=json.loads(path.read_text())
        payload['models']['cv_fold0']['scored_checkpoint_kind']='inference';path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError,'fixed final weights'):self.aggregate()

    def test_training_seen_group_is_rejected(self):
        self.folds[0]['splits']['train'].append(0)
        with self.assertRaisesRegex(ValueError,'training/group leakage'):self.aggregate()

    def test_duplicate_held_group_is_rejected(self):
        self.folds[0]['group_ids']=list(self.folds[0]['group_ids'])
        # Two rows from group0 now claim group3, which is also held by fold1.
        # Remove group3 from this toy fold's training to isolate cross-fold reuse.
        self.folds[0]['group_ids'][0]=3;self.folds[0]['group_ids'][1]=3
        self.folds[0]['splits']['train']=[i for i in self.folds[0]['splits']['train'] if self.folds[0]['group_ids'][i]!=3]
        with self.assertRaisesRegex(ValueError,'training/group leakage'):self.aggregate()


if __name__=='__main__':unittest.main()
