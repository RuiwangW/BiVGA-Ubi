import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from bivga_ubi.download import staging_dir
from bivga_ubi.mapdiff_adapter import MapDiffEmbedder


ROOT = Path(__file__).resolve().parents[1]


def load_check_script():
    spec = importlib.util.spec_from_file_location('mapdiff_check_checkout', ROOT / 'Embedding_work/MapDiff/check_checkout.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CheckoutTests(unittest.TestCase):
    def test_check_paths_and_normalize_text_only(self):
        check = load_check_script()
        with staging_dir(Path.cwd(), 'mapdiff-check-') as root:
            text_file = root / 'code.py'
            binary_file = root / 'stats.pt'
            text_file.write_bytes(b'x = 1\r\n')
            binary_file.write_bytes(b'\x01\r\n')
            expectation = {'code.py': check.blob_id(b'x = 1\n'), 'stats.pt': check.blob_id(b'\x01\r\n')}
            with mock.patch.object(check, 'EXPECTED_FILES', expectation):
                self.assertEqual(check.check_checkout(root), [])
                text_file.write_bytes(b'x = 2\n')
                self.assertEqual(check.check_checkout(root, allow_modified=True), [])
                self.assertIn('code.py differs', check.check_checkout(root)[0])
                binary_file.unlink()
                self.assertEqual(check.check_checkout(root, allow_modified=True), ['missing stats.pt'])


class StubSampler:
    def __init__(self, projection, *, legacy):
        self.projection, self.legacy = projection, legacy
        self.calls = []

    def mc_ddim_sample(self, graph, ipa, *, diverse, step):
        self.calls.append((diverse, step))
        scale = len(self.calls)
        self.projection(torch.full((3, 128), -1.0))  # Earlier pass must be ignored.
        hidden = torch.full((3, 128), float(scale))
        self.projection(hidden)
        return (None, None, hidden) if self.legacy else (None, None)


class MapDiffReadoutTests(unittest.TestCase):
    def test_stock_and_legacy_final_layer_ensemble(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), staging_dir(Path.cwd(), 'mapdiff-test-') as root:
                provider = MapDiffEmbedder.__new__(MapDiffEmbedder)
                provider.root, provider.device, provider.torch, provider.seed = root, torch.device('cpu'), torch, 12
                provider.collator = lambda _: (torch.empty(0), torch.empty(0))
                provider._graph = lambda *_: None
                provider.egnn = SimpleNamespace(lin=torch.nn.Identity())
                provider.model = StubSampler(provider.egnn.lin, legacy=legacy)
                provider.steps, provider.ensemble = 100, 2
                backbone = SimpleNamespace(pdb_sha256='0' * 64)
                # Keep this independent of the upstream checkout, DSSP and pretrained models.
                with mock.patch('bivga_ubi.mapdiff_adapter.write_chain_pdb'):
                    result = provider('AKG', backbone)
                np.testing.assert_array_equal(result, np.full((3, 128), 1.5, dtype=np.float32))
                self.assertEqual(provider.model.calls, [(True, 100), (True, 100)])
                self.assertFalse(provider.egnn.lin._forward_pre_hooks)


if __name__ == '__main__':
    unittest.main()
