"""Training-only class weights and audited replacement-sampler resumption."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from plant_disease_cnn import CNNConfig, COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.sampling import sqrt_class_weights
from plant_disease_cnn.research.training import TrainingConfig, train


class SamplingTests(unittest.TestCase):
    def test_sqrt_weights_are_moderate_and_use_only_supplied_training_counts(self):
        weights,record=sqrt_class_weights([0]*100+[1],classes=2)
        self.assertEqual(record['class_counts'],[100,1])
        self.assertAlmostEqual(float(weights[0]),.1)
        self.assertAlmostEqual(float(weights[-1]),1.)
        self.assertAlmostEqual(record['expected_class_probabilities'][1],1/11)
        with self.assertRaises(ValueError):sqrt_class_weights([0]*3,classes=2)

    def test_weighted_sampler_bn_dropout_and_step_scheduler_resume_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);torch.manual_seed(5)
            pixels=torch.randint(0,256,(117,3,128,128),dtype=torch.uint8)
            (root/'pixels.uint8').write_bytes(pixels.numpy().tobytes())
            metadata={'labels':list(range(39))*3,'class_names':list(COURSEWORK_CLASS_NAMES),
                'group_ids':list(range(117)),
                'splits':{'train':list(range(39)),'validation':list(range(39,78)),'test':list(range(78,117))},
                'preprocessing':{'mode':'RGB','resize':[128,128],'scale':'/255','interpolation':'Pillow bilinear'},
                'dataset_revision':'test'}
            config=TrainingConfig(epochs=2,batch_size=13,device='cpu',threads=2,optimizer='AdamW',scheduler='step',
                sampling_policy='sqrt_class',architecture=CNNConfig(channels=(4,),convs_per_block=1,batch_norm=True,dropout=.2),
                allow_custom_architecture=True)
            with patch('plant_disease_cnn.research.training.inspect_manifest',return_value=(metadata,'fixture')):
                train(config,root,root/'full')
                train(replace(config,epochs=1),root,root/'one')
                train(config,root,root/'resumed',root/'one/last.pt')
            a=torch.load(root/'full/last.pt',weights_only=True);b=torch.load(root/'resumed/last.pt',weights_only=True)
            for key,value in a['model_state_dict'].items():
                torch.testing.assert_close(value,b['model_state_dict'][key],rtol=0,atol=0)
            self.assertTrue(torch.equal(a['loader_rng'],b['loader_rng']))
            self.assertEqual(a['scheduler_state_dict'],b['scheduler_state_dict'])
            self.assertEqual(a['history'][-1]['training_sampling'],b['history'][-1]['training_sampling'])
            sampling=a['history'][-1]['training_sampling']
            self.assertEqual(sampling['draws'],39)
            self.assertLess(sampling['unique_images'],39)
            self.assertEqual(sum(sampling['class_draw_counts']),39)


if __name__=='__main__':unittest.main()
