import os
import unittest
import copy
import json
from pathlib import Path
from plant_disease_cnn.research.native import validate_native_metadata
from plant_disease_cnn.research.data import CachedImages
from tests import test_cherry_cap3 as cap


class NativeResumeTests(unittest.TestCase):
    def assert_nested_equal(self,a,b):cap.CherryCapTests.assert_nested_equal(self,a,b)
    def test_cpu_exact_resume_256(self):cap.CherryCapTests.resume_check(self,'cpu',256)
    @unittest.skipUnless(os.environ.get('PLANTVILLAGE_TEST_MPS')=='1','Explicit Metal preflight')
    def test_metal_exact_resume_256(self):cap.CherryCapTests.resume_check(self,'mps',256)

    @unittest.skipUnless(Path('artifacts/phase8/cache/manifest.json').exists(),'Native preparation required')
    def test_native_contract_rejects_label_split_and_transform_mutations(self):
        m=json.loads(Path('artifacts/phase8/cache/manifest.json').read_text())
        validate_native_metadata(m)
        for key in ('labels','splits','preprocessing'):
            changed=copy.deepcopy(m)
            if key=='labels':changed[key][0]=38
            elif key=='splits':changed[key]['validation'].reverse()
            else:changed[key]['scale']='incorrect'
            with self.assertRaises(ValueError):validate_native_metadata(changed)
        with self.assertRaises(ValueError):CachedImages(Path('artifacts/phase8/cache'),m,'test')


if __name__=='__main__':unittest.main()
