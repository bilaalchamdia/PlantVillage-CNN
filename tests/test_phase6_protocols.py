"""Exploratory manifests cannot alter other classes, test, or CV subject accounting."""

import json
from pathlib import Path
import unittest

from tests import test_research_protocol as fixtures
from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import check_training_protocol
from plant_disease_cnn.research.protocols import EXPLORATORY_E_ID,CHERRY_CV_IDS
from scripts.prepare_phase6 import allocate,cv_folds,build_protocol,spec


class Phase6ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.ResearchProtocolTests('test_explicit_research_contract_accepts_unknown_identity_without_certifying_it')
        self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.root=self.fixture.root;self.anchor_root=self.fixture.output
        self.anchor,self.digest=inspect_manifest(self.anchor_root)
        self.registration=self.root/'registration.json';self.registration.write_text('{"post_hoc":true}\n')
        label=self.anchor['class_names'].index('Cherry___Powdery_mildew')
        self.groups={s:sorted({self.anchor['group_ids'][i] for i in self.anchor['splits'][s] if self.anchor['labels'][i]==label})
                     for s in ('train','validation')}
        self.evidence=self.root/'E_evidence.json'
        self.evidence.write_text(json.dumps({'source_manifest_sha256':self.digest,'candidates':{'train_diversity_E':{
            'training_group_ids':self.groups['train'],'validation_group_ids':self.groups['validation']}}}))

    def test_E_acceptance_keeps_research_and_certification_separate(self):
        out=self.root/'E'
        build_protocol(self.anchor_root,allocate(self.anchor,self.groups['validation']),EXPLORATORY_E_ID,'E',out,
                       self.registration,evidence=self.evidence)
        m,h=inspect_manifest(out/'cache');check_training_protocol(m,h,None)
        self.assertTrue(m['research_training_ready']);self.assertFalse(m['training_ready'])
        self.assertFalse(m['complete_physical_leaf_independence_certified'])
        self.assertEqual(m['splits']['test'],self.anchor['splits']['test'])
        self.assertTrue((out/'cache/pixels.uint8').samefile(self.anchor_root/'pixels.uint8'))

    def test_non_cherry_move_is_rejected_even_when_image_support_and_group_checks_pass(self):
        splits={k:list(v) for k,v in self.anchor['splits'].items()}
        a=next(i for i in splits['train'] if self.anchor['labels'][i]==0)
        b=next(i for i in splits['validation'] if self.anchor['labels'][i]==0)
        splits['train']=sorted([i for i in splits['train'] if i!=a]+[b])
        splits['validation']=sorted([i for i in splits['validation'] if i!=b]+[a])
        with self.assertRaisesRegex(ValueError,'Non-Cherry'):
            build_protocol(self.anchor_root,splits,EXPLORATORY_E_ID,'E',self.root/'bad',self.registration,evidence=self.evidence)

    def test_exploratory_label_cannot_be_removed(self):
        out=self.root/'E'
        build_protocol(self.anchor_root,allocate(self.anchor,self.groups['validation']),EXPLORATORY_E_ID,'E',out,
                       self.registration,evidence=self.evidence)
        path=out/'cache/manifest.json';m=json.loads(path.read_text());m['research_protocol'].pop('post_hoc_exploratory')
        path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'post-hoc'):inspect_manifest(out/'cache')

    def test_CV_requires_complete_nonoverlapping_registered_groups(self):
        groups=sorted(self.groups['train']+self.groups['validation'])
        folds=[groups[:10],groups[10:20],groups[20:]]
        plan=self.root/'cv_plan.json'
        plan.write_text(json.dumps({'source_manifest_sha256':self.digest,'validation_group_sets':folds}))
        out=self.root/'cv0'
        build_protocol(self.anchor_root,allocate(self.anchor,folds[0]),CHERRY_CV_IDS[0],'fold0',out,self.registration,cv_plan=plan)
        inspect_manifest(out/'cache')
        bad=self.root/'bad_cv_plan.json'
        bad.write_text(json.dumps({'source_manifest_sha256':self.digest,'validation_group_sets':[folds[0],folds[0],folds[2]]}))
        with self.assertRaisesRegex(ValueError,'CV coverage'):
            build_protocol(self.anchor_root,allocate(self.anchor,folds[0]),CHERRY_CV_IDS[0],'fold0',self.root/'bad_cv',
                           self.registration,cv_plan=bad)


class CherryFoldAllocationTests(unittest.TestCase):
    def test_three_folds_cover_eleven_groups_once_without_weak_image_support(self):
        label=COURSEWORK_CLASS_NAMES.index('Cherry___Powdery_mildew')
        labels=[];groups=[];splits={'train':[],'validation':[],'test':[]}
        def add(y,split,group):
            row=len(labels);labels.append(y);groups.append(group);splits[split].append(row)
        counter=0
        for y in range(39):
            if y==label:continue
            for split,n in [('train',20),('validation',10),('test',2)]:
                for _ in range(n):add(y,split,counter);counter+=1
        for g,n in enumerate([22,22,6,2,2,1,1,1,1,1,1]):
            for _ in range(n):add(label,'train' if g<3 else 'validation',10000+g)
        for _ in range(2):add(label,'test',20000+len(labels))
        anchor={'labels':labels,'group_ids':groups,'splits':splits,'class_names':list(COURSEWORK_CLASS_NAMES),
                'author_resolved_row_ids':list(range(len(labels))),'quarantined_row_ids':[]}
        folds=cv_folds(anchor)
        self.assertEqual(folds,cv_folds(anchor))
        self.assertEqual(len(set(g for fold in folds for g in fold)),11)
        self.assertEqual(sum(map(len,folds)),11)
        for fold in folds:
            s=allocate(anchor,fold)
            self.assertGreaterEqual(sum(labels[i]==label for i in s['train']),20)
            self.assertGreaterEqual(sum(labels[i]==label for i in s['validation']),10)
            self.assertEqual(s['test'],splits['test'])


if __name__=='__main__':unittest.main()
