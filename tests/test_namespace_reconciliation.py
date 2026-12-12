"""Source-evidence checks for the class-wide Target Spot filename rename."""

import copy
import unittest

from plant_disease_cnn import COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.independence import reconcile_namespace, validate_namespace_proof


class NamespaceReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.name = 'Tomato___Target_Spot'
        label = COURSEWORK_CLASS_NAMES.index(self.name)
        self.records = [
            {'row': i, 'label': label, 'status': 'filename_only', 'author_leaf_ids': [],
             'sources': [{'camera_key': f'com.g_tgs_fl {i+1:04}', 'author_leaf_ids': []}]}
            for i in range(2)
        ]
        self.mapping = {f'com.g_fl {i+1:04}': [self.name + ':::1.0'] for i in range(2)}
        self.table = [{'File Name': f'com.G_Fl {i+1:04}.jpg', 'Leaf #': '1.0'} for i in range(2)]
        self.rule = {'class_name': self.name, 'source_prefix': 'com.g_tgs_fl ',
                     'author_prefix': 'com.g_fl '}

    def test_exact_prefix_bijection_preserves_rows_and_original_evidence(self):
        original = copy.deepcopy(self.records)
        result, proof = reconcile_namespace(self.records, self.mapping, self.table, self.rule)
        self.assertEqual(self.records, original)
        self.assertEqual(proof, {'rows': 2, 'unique_source_frame_keys': 2,
                                 'author_frame_keys': 2, 'bijection': True, 'leaf_groups': 1})
        self.assertEqual([r['row'] for r in result], [0, 1])
        self.assertEqual(result[0]['status'], 'author_namespace_reconciled')
        self.assertEqual(result[0]['sources'][0]['camera_key'], 'com.g_tgs_fl 0001')
        self.assertEqual(result[0]['sources'][0]['author_lookup_key'], 'com.g_fl 0001')

    def test_missing_author_frame_rejects_partial_match(self):
        del self.mapping['com.g_fl 0002']
        with self.assertRaisesRegex(ValueError, 'bijection'):
            reconcile_namespace(self.records, self.mapping, self.table, self.rule)

    def test_frame_number_padding_is_not_normalised_or_guessed(self):
        self.records[0]['sources'][0]['camera_key'] = 'com.g_tgs_fl 1'
        with self.assertRaisesRegex(ValueError, 'bijection'):
            reconcile_namespace(self.records, self.mapping, self.table, self.rule)

    def test_disagreement_between_author_tables_rejects_mapping(self):
        self.table[0]['Leaf #'] = '2.0'
        with self.assertRaisesRegex(ValueError, 'disagree'):
            reconcile_namespace(self.records, self.mapping, self.table, self.rule)

    def test_ambiguous_author_leaf_is_not_selected(self):
        self.mapping['com.g_fl 0001'].append(self.name + ':::2.0')
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            reconcile_namespace(self.records, self.mapping, self.table, self.rule)

    def test_reconciled_status_requires_reproducible_proof(self):
        result, _ = reconcile_namespace(self.records, self.mapping, self.table, self.rule)
        with self.assertRaisesRegex(ValueError, 'lack source proof'):
            validate_namespace_proof({'records': result})


if __name__ == '__main__':
    unittest.main()
