"""The approved sampler preserves class mass, ignores held rows and resumes."""

from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from plant_disease_cnn import CNNConfig,COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.sampling import cherry_cap3_weights,sqrt_class_weights
from plant_disease_cnn.research.training import TrainingConfig,train


def fixture():
    names=list(COURSEWORK_CLASS_NAMES);cherry=names.index('Cherry___Powdery_mildew')
    labels=list(range(39))+[cherry]*48+list(range(39))*2
    train_ids=list(range(87));groups=list(range(len(labels)))
    positions=[i for i in train_ids if labels[i]==cherry];start=0
    for group,count in zip(range(1000,1007),(22,22,1,1,1,1,1)):
        for row in positions[start:start+count]:groups[row]=group
        start+=count
    return {'class_names':names,'labels':labels,'group_ids':groups,'author_resolved_row_ids':train_ids.copy(),
        'splits':{'train':train_ids,'validation':list(range(87,126)),'test':list(range(126,165))},
        'preprocessing':{'mode':'RGB','resize':[128,128],'scale':'/255','interpolation':'Pillow bilinear'},
        'dataset_revision':'unit-test-only'}


class CherryCapTests(unittest.TestCase):
    def test_class_mass_and_other_image_weights_are_preserved(self):
        m=fixture();weights,record=cherry_cap3_weights(m)
        labels=torch.tensor([m['labels'][i] for i in m['splits']['train']]);base,_=sqrt_class_weights(labels)
        cherry=m['class_names'].index('Cherry___Powdery_mildew')
        self.assertTrue(torch.equal(weights[labels!=cherry],base[labels!=cherry]))
        for c in range(39):torch.testing.assert_close(weights[labels==c].sum(),base[labels==c].sum(),rtol=0,atol=1e-12)
        for row in record['cherry_groups']:
            expected=17/49 if row['training_photos']==22 else 3/49
            self.assertAlmostEqual(row['conditional_probability'],expected)
            self.assertLessEqual(row['expected_per_photo_multiplier_vs_reference'],3+1e-12)

    def test_validation_and_test_contents_cannot_influence_weights(self):
        m=fixture();a,record=cherry_cap3_weights(m)
        for row in m['splits']['validation']+m['splits']['test']:
            m['labels'][row]=0;m['group_ids'][row]=99999
        b,other=cherry_cap3_weights(m)
        self.assertTrue(torch.equal(a,b));self.assertEqual(record,other)

    def test_unresolved_training_cherry_is_rejected(self):
        m=fixture();cherry=m['class_names'].index('Cherry___Powdery_mildew')
        m['author_resolved_row_ids'].remove(next(i for i in m['splits']['train'] if m['labels'][i]==cherry))
        with self.assertRaisesRegex(ValueError,'author-resolved'):cherry_cap3_weights(m)

    def assert_nested_equal(self,a,b):
        if isinstance(a,torch.Tensor):torch.testing.assert_close(a.cpu(),b.cpu(),rtol=0,atol=0)
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for key in a:self.assert_nested_equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.assert_nested_equal(x,y)
        else:self.assertEqual(a,b)

    def resume_check(self,device,resolution=128):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);m=fixture();torch.manual_seed(5)
            m['preprocessing']['resize']=[resolution,resolution]
            pixels=torch.randint(0,256,(len(m['labels']),3,resolution,resolution),dtype=torch.uint8)
            (root/'pixels.uint8').write_bytes(pixels.numpy().tobytes())
            config=TrainingConfig(epochs=2,batch_size=29,device=device,threads=2,optimizer='AdamW',
                scheduler='plateau',patience=6,sampling_policy='sqrt_class_cherry_cap3',
                architecture=CNNConfig(channels=(4,),convs_per_block=1,batch_norm=True,dropout=.2),
                allow_custom_architecture=True)
            with patch('plant_disease_cnn.research.training.inspect_manifest',return_value=(m,'fixture')):
                train(config,root,root/'full')
                train(replace(config,epochs=1),root,root/'one')
                train(config,root,root/'resumed',root/'one/last.pt')
            a=torch.load(root/'full/last.pt',weights_only=True,map_location='cpu')
            b=torch.load(root/'resumed/last.pt',weights_only=True,map_location='cpu')
            for key in ('model_state_dict','optimizer_state_dict','scheduler_state_dict','best_model_state_dict',
                        'loader_rng','torch_rng','python_rng','mps_rng','best_score','best_epoch','stale'):
                self.assert_nested_equal(a[key],b[key])
            self.assertEqual(a['history'][-1]['training_sampling'],b['history'][-1]['training_sampling'])
            self.assertEqual(sum(a['history'][-1]['training_sampling']['class_draw_counts']),87)
            self.assertIn('cherry_image_draws',a['history'][-1]['training_sampling'])

    def test_cpu_bn_dropout_plateau_resume_is_exact(self):self.resume_check('cpu')

    @unittest.skipUnless(os.environ.get('PLANTVILLAGE_TEST_MPS')=='1','Explicit Metal-access preflight only')
    def test_mps_bn_dropout_plateau_resume_is_exact(self):self.resume_check('mps')


if __name__=='__main__':unittest.main()
