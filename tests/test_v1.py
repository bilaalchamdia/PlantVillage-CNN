"""Architecture, metrics and interrupted-run correctness checks for V1."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from plant_disease_cnn import CNNConfig, COURSEWORK_CLASS_NAMES, PlantDiseaseCNNV1
from plant_disease_cnn.research.metrics import classification_metrics
from plant_disease_cnn.research.training import TrainingConfig, train


class V1Tests(unittest.TestCase):
    def test_dataset_contract_rejects_overlap_and_transform_mismatch(self):
        import json,copy
        from plant_disease_cnn import COURSEWORK_DATASET_REVISION
        from plant_disease_cnn.research.data import inspect_manifest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with (root/'pixels.uint8').open('wb') as f:f.truncate(117*3*128*128)
            metadata={'class_names':list(COURSEWORK_CLASS_NAMES),'dataset_revision':COURSEWORK_DATASET_REVISION,
                'labels':list(range(39))*3,'records':[{'label':i%39,'pixel_sha256':str(i)} for i in range(117)],
                'splits':{'train':list(range(39)),'validation':list(range(39,78)),'test':list(range(78,117))},
                'preprocessing':{'mode':'RGB','resize':[128,128],'interpolation':'Pillow bilinear','scale':'/255','augmentation':None}}
            path=root/'manifest.json';path.write_text(json.dumps(metadata));inspect_manifest(root)
            bad=copy.deepcopy(metadata);bad['splits']['validation'][0]=0;path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'Overlapping'):inspect_manifest(root)
            bad=copy.deepcopy(metadata);bad['preprocessing']['scale']='raw bytes';path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'preprocessing'):inspect_manifest(root)

    def test_resume_recovers_custom_bn_architecture_and_all_state(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);torch.manual_seed(5)
            pixels=torch.randint(0,256,(117,3,128,128),dtype=torch.uint8)
            (root/'pixels.uint8').write_bytes(bytes(pixels.flatten().tolist()))
            metadata={'labels':list(range(39))*3,'splits':{'train':list(range(39)),'validation':list(range(39,78)),'test':list(range(78,117))},
                      'preprocessing':{'mode':'RGB','resize':[128,128],'scale':'/255','interpolation':'Pillow bilinear'},'dataset_revision':'test'}
            architecture=CNNConfig(channels=(4,),convs_per_block=1,batch_norm=True,dropout=.2)
            config=TrainingConfig(epochs=2,batch_size=39,device='cpu',threads=2,
                optimizer='AdamW',scheduler='plateau',architecture=architecture,allow_custom_architecture=True)
            with patch('plant_disease_cnn.research.training.inspect_manifest',return_value=(metadata,'testhash')):
                train(config,root,root/'full')
                train(replace(config,epochs=1),root,root/'one')
                legacy=torch.load(root/'one/last.pt',weights_only=True)
                legacy['model_config'].pop('first_pool')
                legacy['training_config']['architecture'].pop('first_pool')
                legacy['training_config'].pop('augmentation_policy')
                legacy['training_config'].pop('sampling_policy')
                torch.save(legacy,root/'legacy_last.pt')
                train(replace(config,allow_historical_leaf_overlap=True),root,root/'explicit_resumed',root/'legacy_last.pt')
                # Neither repeat the custom architecture nor infer generic defaults.
                train(replace(config,architecture=None,allow_custom_architecture=False),root,root/'resumed',root/'one/last.pt')
            a=torch.load(root/'full/last.pt',weights_only=True);b=torch.load(root/'resumed/last.pt',weights_only=True)
            explicit=torch.load(root/'explicit_resumed/last.pt',weights_only=True)
            self.assertEqual(tuple(b['model_config']['channels']),(4,))
            for name,value in a['model_state_dict'].items():torch.testing.assert_close(value,b['model_state_dict'][name],rtol=0,atol=0)
            for name,value in a['model_state_dict'].items():torch.testing.assert_close(value,explicit['model_state_dict'][name],rtol=0,atol=0)
            self.assertEqual(a['scheduler_state_dict'],b['scheduler_state_dict'])
            for key in ('torch_rng','loader_rng'):torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            self.assertEqual(a['python_rng'],b['python_rng'])
            for index,state in a['optimizer_state_dict']['state'].items():
                for key,value in state.items():torch.testing.assert_close(value,b['optimizer_state_dict']['state'][index][key],rtol=0,atol=0)

    def test_complete_near_duplicate_interface_is_independent_of_examples_cap(self):
        from plant_disease_cnn.research.data import flagged_validation_ids
        audit={'flagged_validation_records':300,'flagged_validation_row_ids':list(range(300)),
               'examples':[{'validation_row':i} for i in range(200)]}
        self.assertEqual(len(flagged_validation_ids(audit)),300)
        del audit['flagged_validation_row_ids']
        with self.assertRaisesRegex(ValueError,'capped/incomplete'):flagged_validation_ids(audit)

    def test_adamw25_profile_is_explicit(self):
        import subprocess,json,sys
        result=subprocess.check_output([sys.executable,'-m','scripts.train_v1','--profile','configs/v1_adamw25.json','--dry-run'],text=True)
        effective=json.loads(result)
        self.assertEqual(effective['effective_training']['optimizer'],'AdamW')
        self.assertEqual(effective['effective_training']['epochs'],25)
        self.assertEqual(effective['effective_training']['patience'],5)
        self.assertEqual(effective['effective_architecture']['channels'],[32,64,128,256])

    def test_generic_configuration_cannot_silently_replace_v1(self):
        with self.assertRaisesRegex(ValueError,'four stages'):
            PlantDiseaseCNNV1(CNNConfig())
        custom=PlantDiseaseCNNV1(CNNConfig(channels=(4,),convs_per_block=1),allow_custom_architecture=True)
        self.assertEqual(len(custom.features),1)
    def test_perturbations_preserve_source_and_repeat_noise(self):
        from scripts.evaluate_v1 import perturb
        source=torch.rand(2,3,128,128);before=source.clone()
        for kind in ('clean','brightness:0.75','rotation:15','blur_sigma1',
                     'noise_std0.01','noise_std0.03','noise_std0.05','noise_std0.08','border15pct_gray'):
            a=perturb(source,kind,torch.Generator().manual_seed(42))
            b=perturb(source,kind,torch.Generator().manual_seed(42))
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            torch.testing.assert_close(source,before,rtol=0,atol=0)
            self.assertEqual(a.shape,source.shape)
            self.assertTrue(torch.isfinite(a).all())

    def test_v1_shapes_gradients_and_parameters(self):
        model=PlantDiseaseCNNV1()
        self.assertEqual(sum(p.numel() for p in model.parameters()),1_183_239)
        for size in (128,256):
            model.eval()
            with torch.no_grad():output=model(torch.randn(1,3,size,size))
            self.assertEqual(tuple(output.shape),(1,39))
            self.assertTrue(torch.isfinite(output).all())
        model.train();model(torch.randn(2,3,128,128)).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_average_first_pool_is_explicit_and_checkpoint_compatible(self):
        from dataclasses import replace
        from plant_disease_cnn.v1 import V1_CONFIG
        old=V1_CONFIG.to_dict();old.pop('first_pool')
        self.assertEqual(CNNConfig.from_dict(old),V1_CONFIG)
        reference=PlantDiseaseCNNV1()
        candidate=PlantDiseaseCNNV1(replace(V1_CONFIG,first_pool='avg'))
        candidate.load_state_dict(reference.state_dict(),strict=True)
        self.assertIsInstance(candidate.features[0][-1],torch.nn.AvgPool2d)
        self.assertTrue(all(isinstance(b[-1],torch.nn.MaxPool2d) for b in candidate.features[1:]))
        self.assertEqual(sum(p.numel() for p in candidate.parameters()),1_183_239)
        with self.assertRaises(ValueError):replace(V1_CONFIG,first_pool='invalid')

    def test_metrics_known_probabilities_and_undefined_policy(self):
        names=('Apple___healthy','Apple___disease','Background_without_leaves')
        probabilities=torch.tensor([[.8,.1,.1],[.7,.2,.1],[.1,.1,.8]])
        report=classification_metrics(probabilities,torch.tensor([0,1,2]),names,bins=2)
        self.assertAlmostEqual(report['accuracy'],2/3,places=6)
        self.assertEqual(report['disease_status']['false_healthy_count'],1)
        self.assertAlmostEqual(report['disease_status']['per_class'][0]['f1'],2/3,places=6)
        self.assertTrue(report['disease_status']['per_class'][1]['precision_undefined'])
        self.assertAlmostEqual(report['macro_precision'],.5,places=6)
        self.assertTrue(report['per_class'][1]['precision_undefined'])
        self.assertAlmostEqual(report['ece'],.1,places=6)
        self.assertEqual(report['top3_accuracy'],1)

    def test_exact_resume_and_loss_based_early_stopping(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);torch.manual_seed(5)
            pixels=torch.randint(0,256,(117,3,128,128),dtype=torch.uint8)
            (root/'pixels.uint8').write_bytes(bytes(pixels.flatten().tolist()))
            metadata={'labels':list(range(39))*3,'splits':{'train':list(range(39)),'validation':list(range(39,78)),'test':list(range(78,117))},
                      'preprocessing':{'mode':'RGB','resize':[128,128],'scale':'/255','interpolation':'Pillow bilinear'},'dataset_revision':'test'}
            def small(kind,config=None,**kwargs):
                return PlantDiseaseCNNV1(CNNConfig(channels=(4,),convs_per_block=1),allow_custom_architecture=True)
            with patch('plant_disease_cnn.research.training.inspect_manifest',return_value=(metadata,'testhash')),patch('plant_disease_cnn.research.training.make_model',side_effect=small):
                train(TrainingConfig(epochs=2,batch_size=39,device='cpu',threads=2,optimizer='AdamW',scheduler='plateau'),root,root/'full')
                train(TrainingConfig(epochs=1,batch_size=39,device='cpu',threads=2,optimizer='AdamW',scheduler='plateau'),root,root/'one')
                train(TrainingConfig(epochs=2,batch_size=39,device='cpu',threads=2,optimizer='AdamW',scheduler='plateau'),root,root/'resumed',root/'one/last.pt')
                a=torch.load(root/'full/last.pt',weights_only=True);b=torch.load(root/'resumed/last.pt',weights_only=True)
                for name,value in a['model_state_dict'].items():torch.testing.assert_close(value,b['model_state_dict'][name],rtol=0,atol=0)
                train(TrainingConfig(epochs=2,batch_size=39,device='cpu',threads=2,augmentation=True),root,root/'aug_full')
                train(TrainingConfig(epochs=1,batch_size=39,device='cpu',threads=2,augmentation=True),root,root/'aug_one')
                train(TrainingConfig(epochs=2,batch_size=39,device='cpu',threads=2,augmentation=True),root,root/'aug_resume',root/'aug_one/last.pt')
                a=torch.load(root/'aug_full/last.pt',weights_only=True);b=torch.load(root/'aug_resume/last.pt',weights_only=True)
                for name,value in a['model_state_dict'].items():torch.testing.assert_close(value,b['model_state_dict'][name],rtol=0,atol=0)
                noise=dict(batch_size=39,device='cpu',threads=2,augmentation=True,augmentation_policy='noise_only',noise_std_max=.05)
                train(TrainingConfig(epochs=2,**noise),root,root/'noise_full')
                train(TrainingConfig(epochs=1,**noise),root,root/'noise_one')
                train(TrainingConfig(epochs=2,**noise),root,root/'noise_resume',root/'noise_one/last.pt')
                a=torch.load(root/'noise_full/last.pt',weights_only=True);b=torch.load(root/'noise_resume/last.pt',weights_only=True)
                for name,value in a['model_state_dict'].items():torch.testing.assert_close(value,b['model_state_dict'][name],rtol=0,atol=0)
                result=train(TrainingConfig(epochs=5,batch_size=39,device='cpu',threads=2,lr=1e-300,patience=1),root,root/'stop')
                self.assertTrue(result['early_stopped']);self.assertEqual(len(result['history']),2)
                self.assertEqual(result['best_epoch'],1)


if __name__=='__main__':unittest.main()
