"""Lineage ambiguity and group/test protection regressions."""

import unittest

from plant_disease_cnn.research.independence import author_ids,camera_key,canonical_class,check_training_protocol
from scripts.build_grouped_split import validate_group_split
from plant_disease_cnn import COURSEWORK_DATASET_REVISION


class IndependenceTests(unittest.TestCase):
    def test_known_leakage_and_incomplete_drafts_block_training(self):
        audit={'parent_manifest_sha256':'old','historical_validation_rows_with_leaf_in_training':3}
        with self.assertRaisesRegex(ValueError,'Known author-leaf leakage'):
            check_training_protocol({},'old',audit)
        check_training_protocol({},'new',audit)
        check_training_protocol({},'old',audit,allow_historical_leaf_overlap=True)
        with self.assertRaisesRegex(ValueError,'not training-ready'):
            check_training_protocol({'training_ready':False},'new',audit,True)

    def test_reformatting_a_known_dataset_manifest_does_not_bypass_guard(self):
        audit={'parent_manifest_sha256':'old','historical_validation_rows_with_leaf_in_training':3}
        with self.assertRaisesRegex(ValueError,'Known author-leaf leakage'):
            check_training_protocol({'dataset_revision':COURSEWORK_DATASET_REVISION},'changed-digest',audit)

    def test_class_alias_and_frame_copy_normalisation(self):
        self.assertEqual(canonical_class('Apple_Frogeye Spot'),'Apple___Black_rot')
        self.assertEqual(canonical_class('Corn_(maize)___Common_rust_'),'Corn___Common_rust')
        self.assertEqual(camera_key('uuid___RS_HL 100 copy 2.JPG'),'rs_hl 100')

    def test_ambiguous_author_identity_is_not_arbitrarily_selected(self):
        mapping={'rs_hl 100':['Apple___healthy:::1.0','Apple___healthy:::2.0','Peach___healthy:::9.0']}
        self.assertEqual(author_ids('x___RS_HL 100.JPG','Apple___healthy',mapping),
                         ['Apple___healthy:::1.0','Apple___healthy:::2.0'])

    def test_shared_groups_are_rejected_even_when_rows_are_disjoint(self):
        with self.assertRaisesRegex(ValueError,'Group crosses'):
            validate_group_split({'train':[0],'validation':[1],'test':[2]},[],[5,5,6],[2],3)

    def test_test_siblings_are_quarantined_and_test_cannot_move(self):
        splits={'train':[0],'validation':[1],'test':[2]}
        validate_group_split(splits,[3],[0,1,2,2],[2],4)
        with self.assertRaisesRegex(ValueError,'Reserved test changed'):
            validate_group_split(splits,[3],[0,1,2,2],[3],4)
        with self.assertRaisesRegex(ValueError,'Unjustified quarantine'):
            validate_group_split(splits,[3],[0,1,2,9],[2],4)


if __name__=='__main__':unittest.main()
