"""Qualified research acceptance cannot bypass source, support or certification checks."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from plant_disease_cnn import COURSEWORK_CLASS_NAMES, COURSEWORK_DATASET_REVISION
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import RESEARCH_MANIFEST_SCHEMA, check_training_protocol
from plant_disease_cnn.research.protocols import PROTOCOL_ID, LIMITATIONS, describe, fingerprint
from scripts.materialize_grouped_protocol import materialize
from scripts.prepare_phase5 import spec


class ResearchProtocolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name); parent = self.root/'parent'; parent.mkdir()
        labels = list(range(39))*32; n = len(labels)
        original = {'class_names':list(COURSEWORK_CLASS_NAMES),'dataset_revision':COURSEWORK_DATASET_REVISION,
            'records':[{'label':y,'pixel_sha256':f'pixel-{i}'} for i,y in enumerate(labels)],'labels':labels,
            'splits':{'train':list(range(780)),'validation':list(range(780,1170)),'test':list(range(1170,n))},
            'preprocessing':{'mode':'RGB','resize':[128,128],'interpolation':'Pillow bilinear','scale':'/255','augmentation':None}}
        self.write(parent/'manifest.json',original)
        with (parent/'pixels.uint8').open('wb') as stream: stream.truncate(n*3*128*128)
        lineage = {'manifest_sha256':spec(parent/'manifest.json')['sha256'],'lineage_valid':True,
            'decode_errors':[],'class_conflicts':[],
            'records':[{'row':i,'label':y,'status':'author_resolved' if i else 'source_unmatched',
                        'author_leaf_ids':[f'leaf-{i}'] if i else [],'sources':[]} for i,y in enumerate(labels)]}
        self.write(self.root/'lineage.json',lineage)
        draft = {'parent_manifest_sha256':lineage['manifest_sha256'],'splits':original['splits'],
                 'quarantined_row_ids':[],'group_ids':list(range(n)),'author_resolved_row_ids':list(range(1,n))}
        self.write(self.root/'draft.json',draft)
        materialize(parent,self.root/'draft.json',self.root/'lineage.json',self.root/'grouped')
        source,digest = inspect_manifest(self.root/'grouped')
        summary = describe(source); decision = {'performance_used':False}
        self.write(self.root/'decision.json',decision)
        self.write(self.root/'comparison.json',{'selected':'A','candidates':{'A':{'summary':summary}},'decision_rule':decision})
        acceptance = {'selected_protocol':PROTOCOL_ID,'source_grouped_manifest_sha256':digest,
            'selected_summary':summary,'split_fingerprint_sha256':fingerprint(source),
            'performance_used_for_split_selection':False,'comparison':spec(self.root/'comparison.json'),
            'decision_rule':spec(self.root/'decision.json')}
        self.write(self.root/'acceptance.json',acceptance)
        research = copy.deepcopy(source)
        research.update(schema=RESEARCH_MANIFEST_SCHEMA,structurally_valid=True,research_training_ready=True,
            known_identity_disjoint=True,research_protocol={'identifier':PROTOCOL_ID,
                'source_grouped_view':spec(self.root/'grouped/manifest.json'),
                'acceptance':spec(self.root/'acceptance.json'),'limitations':LIMITATIONS})
        self.output = self.root/'research';self.output.mkdir()
        self.write(self.output/'manifest.json',research)
        (self.output/'pixels.uint8').symlink_to(parent/'pixels.uint8')

    def write(self,path,value): path.write_text(json.dumps(value,indent=2)+'\n')

    def edit(self,callback):
        path=self.output/'manifest.json'; value=json.loads(path.read_text());callback(value);self.write(path,value)

    def test_explicit_research_contract_accepts_unknown_identity_without_certifying_it(self):
        metadata,digest=inspect_manifest(self.output)
        check_training_protocol(metadata,digest,None)
        self.assertFalse(metadata['training_ready'])
        self.assertFalse(metadata['complete_physical_leaf_independence_certified'])
        self.assertTrue(metadata['research_training_ready'])

    def test_old_draft_cannot_be_accepted_by_adding_readiness_flags(self):
        metadata,digest=inspect_manifest(self.root/'grouped')
        metadata.update(research_training_ready=True,structurally_valid=True,known_identity_disjoint=True)
        with self.assertRaisesRegex(ValueError,'not training-ready'):
            check_training_protocol(metadata,digest,None,True)

    def test_research_acceptance_cannot_claim_full_certification(self):
        self.edit(lambda m:m.update(complete_physical_leaf_independence_certified=True))
        with self.assertRaises(ValueError): inspect_manifest(self.output)

    def test_modified_decision_evidence_is_detected(self):
        self.write(self.root/'decision.json',{'performance_used':True})
        with self.assertRaisesRegex(ValueError,'hash mismatch'): inspect_manifest(self.output)

    def test_unknown_identity_limitations_cannot_be_omitted(self):
        self.edit(lambda m:m['research_protocol'].update(limitations=[]))
        with self.assertRaisesRegex(ValueError,'missing limitations'): inspect_manifest(self.output)

    def test_research_view_cannot_change_the_accepted_partition(self):
        self.edit(lambda m:m['splits']['validation'].reverse())
        with self.assertRaises(ValueError): inspect_manifest(self.output)


if __name__ == '__main__': unittest.main()
