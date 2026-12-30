import csv
import unittest
from pathlib import Path

import numpy as np
import torch

from bivga_ubi.download import staging_dir
from bivga_ubi.graphs import PairDataset, main as graph_main, window_indices
from bivga_ubi.sites import prepare, read_sites, save_sites
from bivga_ubi.structures import read_backbone


class SiteTests(unittest.TestCase):
    def test_fasta_fills_missing_sequence_without_inventing_labels(self):
        with staging_dir(Path.cwd(), 'bivga-test-') as tmp:
            (tmp / 'proteins.fa').write_text('>toy\nAKGDK\n', encoding='utf-8')
            (tmp / 'raw.csv').write_text('Entry,Position,Ubiquitination\ntoy,2,1\n', encoding='utf-8')
            sites = prepare(tmp / 'raw.csv', fasta=[tmp / 'proteins.fa'], all_lysines=True)
            self.assertEqual([(s.site_id, s.label) for s in sites], [('toy_2', 1), ('toy_5', None)])
            save_sites(sites, tmp / 'normalized.csv')
            self.assertEqual(sites, read_sites(tmp / 'normalized.csv'))
            with self.assertRaisesRegex(ValueError, 'No full sequence'):
                prepare(tmp / 'raw.csv')
            (tmp / 'wrong.csv').write_text('Entry,Sequence,Position\ntoy,AKGDK,3\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'is not a K'):
                prepare(tmp / 'wrong.csv')

    def test_pupylation_and_exact_accession_key(self):
        with staging_dir(Path.cwd(), 'bivga-test-') as tmp:
            (tmp / 'source.csv').write_text('Entry_position,Sequence,Pupylation\nfixture_1,KGA,0\n', encoding='utf-8')
            self.assertEqual([(s.entry, s.position, s.label) for s in read_sites(tmp / 'source.csv')], [('fixture', 1, 0)])


def fixture_pdb(path, residues):
    names = {'A': 'ALA', 'K': 'LYS', 'G': 'GLY', 'D': 'ASP'}
    atom_id = 1
    with path.open('x', encoding='ascii') as pdb:
        for i, residue in enumerate(residues, 1):
            for j, atom in enumerate(('N', 'CA', 'C', 'O')):
                x, y, z = i * 3.7 + j * 0.35, j * 0.45, (i % 3) * 0.2
                pdb.write(f'ATOM  {atom_id:5d} {atom:^4s} {names[residue]:>3} A{i:4d}    '
                          f'{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{90.0:6.2f}          {atom[0]:>2s}\n')
                atom_id += 1
        pdb.write('END\n')


class GraphTests(unittest.TestCase):
    def test_whole_graph_local_subgraphs_and_efmf(self):
        with staging_dir(Path.cwd(), 'bivga-test-') as tmp:
            seq = 'AKGDKAK'
            (tmp / 'pdb').mkdir()
            fixture_pdb(tmp / 'pdb' / 'toy.pdb', seq)
            backbone = read_backbone(tmp / 'pdb' / 'toy.pdb', seq)
            self.assertEqual(backbone.coordinates.shape, (7, 4, 3))
            rng = np.random.default_rng(0)
            for name, width in [('esmc', 1152), ('esmif', 512), ('mapdiff', 128)]:
                directory = tmp / 'features' / name
                directory.mkdir(parents=True)
                np.save(directory / 'toy.npy', rng.standard_normal((len(seq), width), dtype=np.float32))
            with (tmp / 'sites.csv').open('w', newline='', encoding='utf-8') as handle:
                csv.writer(handle).writerows([['Entry', 'Sequence', 'Position', 'Label'], ['toy', seq, 2, 1], ['toy', seq, 7, '']])
            self.assertEqual(graph_main([
                '--sites', str(tmp / 'sites.csv'), '--features-dir', str(tmp / 'features'),
                '--structures-dir', str(tmp / 'pdb'), '--graph-dir', str(tmp / 'graphs'),
                '--features', 'esmc', 'efmf', '--local-dir', str(tmp / 'local'), '--seq-feature', 'esmc',
                '--str-feature', 'efmf', '--window', '5', '--basis', 'seqbase',
            ]), 0)
            dataset = PairDataset(read_sites(tmp / 'sites.csv'), tmp / 'graphs', 'esmc', 'efmf', 5, 'seqbase')
            seq_graph, str_graph, label = dataset[0]
            self.assertEqual(label, 1)
            self.assertEqual((seq_graph.x.shape, str_graph.x[0].shape), ((4, 1152), (4, 640)))
            self.assertEqual(seq_graph.base1_indices.tolist(), [1, 2, 3, 4])
            self.assertTrue(torch.equal(seq_graph.base1_indices, str_graph.base1_indices))
            self.assertIsNone(dataset[1][2])
            self.assertIn(6, window_indices(7, 5, 7, 'strbase', torch.from_numpy(backbone.coordinates)).tolist())
            self.assertTrue((tmp / 'local' / 'seqbase' / 'window_size_5' / 'esmc__efmf' / 'toy_2.pt').is_file())


if __name__ == '__main__':
    unittest.main()
