import csv
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from bivga_ubi.catalog import (
    _index, check_model, checkpoint_threshold, get_model, parse_checkpoint,
)
from bivga_ubi.download import ARCHIVES, ARCHIVE_BY_DATASET, staging_dir, unpack


HUMAN_ID = 'Homo_Ubi/GAGVA_seqbase_esmc_esmif/w35_batch128_seqbase'


class CatalogTests(unittest.TestCase):
    def test_release_coverage(self):
        counts = Counter(spec.dataset for spec in _index().values())
        self.assertEqual(len(counts), 8)
        self.assertEqual(sum(counts.values()), 410)
        self.assertEqual(counts['Homo_Ubi'], 168)
        self.assertEqual(counts['Atlas_Ubi'], 98)
        self.assertEqual(set(ARCHIVES), {'Datasets', *ARCHIVE_BY_DATASET.values()})
        self.assertEqual({spec.family for spec in _index().values()}, {'GAGV', 'GAGVA', 'GA', 'GVA'})
        self.assertEqual(sum(spec.finetune for spec in _index().values()), 72)

    def test_structure_and_label_selection(self):
        self.assertEqual(get_model(HUMAN_ID).structure_source, 'highplddt')
        spec = get_model('Atlas_Ubi/GVA_seqbase_esmc_mapdiff_alphafoldDB/w25_batch128_seqbase')
        self.assertEqual((spec.family, spec.str_feature, spec.structure_source), ('GVA', 'mapdiff', 'alphafoldDB'))
        spec = get_model('Escherichia_coli/GAGVA_seqbase_esmc_esmif/w35_batch128_seqbase-finetune')
        self.assertTrue(spec.finetune)
        self.assertEqual(spec.label_column, 'Pupylation')

    def test_reject_inconsistent_checkpoint_path(self):
        with self.assertRaisesRegex(ValueError, 'Inconsistent window'):
            parse_checkpoint(get_model(HUMAN_ID).checkpoint.replace('w35_', 'w34_'))

    def test_threshold_tied_validation_mcc(self):
        spec = get_model(HUMAN_ID)
        with staging_dir(Path.cwd(), 'bivga-test-') as tmp:
            checkpoint = tmp / spec.checkpoint
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            with checkpoint.with_name('history_epoch_train.csv').open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerows([['Epoch', 'Val_MCC', 'best_thr'], [9, 0.3, 0.44], [10, 0.4, 0.62], [11, 0.4, 0.71]])
            self.assertEqual(checkpoint_threshold(checkpoint), 0.62)
            self.assertEqual(check_model(spec, tmp), 0.62)
            self.assertEqual(checkpoint_threshold(checkpoint.with_name('checkpoint11.pth')), 0.71)


class ArchiveTests(unittest.TestCase):
    def test_unpacks_model_into_correct_location_without_overwrite(self):
        spec = get_model(HUMAN_ID)
        folder = spec.checkpoint.split('/')[0]
        with staging_dir(Path.cwd(), 'bivga-test-') as tmp:
            archive = tmp / 'mock.zip'
            with ZipFile(archive, 'w') as handle:
                handle.writestr(spec.checkpoint, b'fixture')
            destination = tmp / 'Models_file' / folder
            unpack(archive, destination, folder)
            file = tmp / 'Models_file' / spec.checkpoint
            self.assertEqual(file.read_bytes(), b'fixture')
            with self.assertRaises(FileExistsError):
                unpack(archive, destination, folder)


if __name__ == '__main__':
    unittest.main()
