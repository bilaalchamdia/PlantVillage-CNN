"""End-to-end grouped-cache validation with synthetic, fully accounted records."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from plant_disease_cnn import COURSEWORK_CLASS_NAMES,COURSEWORK_DATASET_REVISION
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import check_training_protocol,validate_identity_links
from scripts.materialize_grouped_protocol import materialize


class GroupedManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.parent=self.root/'parent';self.parent.mkdir()
        labels=list(range(39))*4;groups=list(range(117))+list(range(78,117))
        metadata={'class_names':list(COURSEWORK_CLASS_NAMES),'dataset_revision':COURSEWORK_DATASET_REVISION,
            'records':[{'label':y,'pixel_sha256':f'pixel-{i}'} for i,y in enumerate(labels)],'labels':labels,
            'splits':{'train':list(range(39))+list(range(117,156)),'validation':list(range(39,78)),'test':list(range(78,117))},
            'preprocessing':{'mode':'RGB','resize':[128,128],'interpolation':'Pillow bilinear','scale':'/255','augmentation':None}}
        self.parent_path=self.parent/'manifest.json';self.write(self.parent_path,metadata)
        with (self.parent/'pixels.uint8').open('wb') as f:f.truncate(156*3*128*128)
        digest=hashlib.sha256(self.parent_path.read_bytes()).hexdigest()
        lineage={'manifest_sha256':digest,'lineage_valid':True,'decode_errors':[],'class_conflicts':[],
            'records':[{'row':i,'label':y,'author_leaf_ids':[f'leaf-{groups[i]}'] if i else [],
                        'status':'author_resolved' if i else 'source_unmatched','sources':[]}
                       for i,y in enumerate(labels)]}
        self.lineage=self.root/'lineage.json';self.write(self.lineage,lineage)
        draft={'parent_manifest_sha256':digest,
            'splits':{'train':list(range(39)),'validation':list(range(39,78)),'test':list(range(78,117))},
            'quarantined_row_ids':list(range(117,156)),'group_ids':groups,'author_resolved_row_ids':list(range(1,156))}
        self.draft=self.root/'draft.json';self.write(self.draft,draft)
        self.output=self.root/'grouped'
        self.report=materialize(self.parent,self.draft,self.lineage,self.output)

    def write(self,path,value):path.write_text(json.dumps(value,indent=2)+'\n')

    def change(self,callback):
        path=self.output/'manifest.json';value=json.loads(path.read_text());callback(value);self.write(path,value)

    def test_shared_cache_is_valid_but_training_remains_blocked(self):
        metadata,digest=inspect_manifest(self.output)
        self.assertTrue(self.report['test_ids_and_order_preserved'])
        self.assertTrue((self.output/'pixels.uint8').samefile(self.parent/'pixels.uint8'))
        self.assertEqual(len(metadata['quarantined_row_ids']),39)
        with self.assertRaisesRegex(ValueError,'not training-ready'):
            check_training_protocol(metadata,digest,None,True)

    def test_unknown_identity_cannot_be_promoted_by_a_flag(self):
        self.change(lambda m:m.update(training_ready=True,complete_physical_leaf_independence_certified=True))
        with self.assertRaisesRegex(ValueError,'Unresolved identities'):
            inspect_manifest(self.output)

    def test_cohort_cannot_include_rows_outside_validation(self):
        self.change(lambda m:m['cohorts']['author_resolved_validation'].append(1))
        with self.assertRaisesRegex(ValueError,'cohort'):
            inspect_manifest(self.output)

    def test_source_manifest_changes_are_detected(self):
        parent=json.loads(self.parent_path.read_text());parent['labels'][0]=1;self.write(self.parent_path,parent)
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            inspect_manifest(self.output)

    def test_test_order_is_checked_against_parent_even_if_draft_changes(self):
        draft=json.loads(self.draft.read_text());draft['splits']['test'].reverse();self.write(self.draft,draft)
        def edit(m):
            m['splits']['test']=draft['splits']['test']
            m['provenance']['draft']['sha256']=hashlib.sha256(self.draft.read_bytes()).hexdigest()
        self.change(edit)
        with self.assertRaisesRegex(ValueError,'Reserved test changed'):
            inspect_manifest(self.output)

    def test_distinct_group_names_do_not_hide_a_shared_author_identity(self):
        records=json.loads(self.parent_path.read_text())['records'];lineage=json.loads(self.lineage.read_text())
        lineage['records'][40]['author_leaf_ids']=lineage['records'][1]['author_leaf_ids']
        groups=json.loads(self.draft.read_text())['group_ids']
        with self.assertRaisesRegex(ValueError,'identity link'):
            validate_identity_links(records,groups,lineage)

    def test_extra_partitions_cannot_bypass_row_accounting(self):
        self.change(lambda m:m['splits'].update(untracked=[0]))
        with self.assertRaisesRegex(ValueError,'Unexpected modelling partitions'):
            inspect_manifest(self.output)


if __name__=='__main__':unittest.main()
