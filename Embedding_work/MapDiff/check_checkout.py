"""Check a local MapDiff checkout before extracting BiVGA-Ubi features."""

import argparse
import hashlib
import shutil
from pathlib import Path


REFERENCE = '6c1299584b71d3c53ad42e1d591459a59f299ed3'
# Git blob IDs from the official tree of REFERENCE, not hashes of model weights.
EXPECTED_FILES = {
    'LICENSE': '6a8d440d89965840068bbda924ed782d979cd95d',
    'conf/inference.yaml': '1594d90c24e5681e2d81fd78b536c0ba5a6b8bd3',
    'conf/comet/basic.yaml': 'e314b1665ebbe09068efe785decdc199595878ac',
    'conf/dataset/cath.yaml': '2a9aefd0a0b1a56f7e2a9c93e606e2ff568ed0b0',
    'conf/model/egnn.yaml': '82495da95e4ddf6deef3cae735c8a165b7b40886',
    'conf/diffusion/discrete_default.yaml': 'b5562847c004cbe5f671c57f47b4f2e24edb5ee2',
    'conf/mask_prior/default.yaml': '94874d622cc91218bfbc111283cc78ede39b00fd',
    'conf/train/train_diff.yaml': '218149dfff3fffa053aa06931e53a7efa915fe05',
    'data/generate_graph_cath.py': '649157c5ea867ed4d4c275aa655c75c668523454',
    'data/source/train_marginal_x.pt': '9b949c6b1b169b1c4ee49125545e422f434f4ecf',
    'dataloader/cath_dataset.py': '741df0f4462ac69204cc5b901be6c22b991ce4e8',
    'dataloader/collator.py': '170774933c49ed98ecf53c53c0e9e1f49ace9b94',
    'dataloader/large_dataset.py': '16e51e5675025ec92341e24615c4a1991318a11c',
    'dataloader/utils.py': '60975fb102ad5ca141b21b2939a45f374dea7d62',
    'model/diffusion.py': '76d6f1067aa96c8a52c64a60a7f90952f85ce6b2',
    'model/egnn_pytorch/egnn_net.py': '7970f8626149d93b70b52489421c208d53d22741',
    'model/egnn_pytorch/egnn_pyg.py': '04bbb14b305ebc2e7904af68ae55a20dafea113b',
    'model/egnn_pytorch/utils.py': 'f6d621b15567f90c32856320494e928b91ac41b0',
    'model/ipa/ipa_attn.py': '2d130b5e605d8be287cfa8747c733028cbd7aed0',
    'model/ipa/ipa_net.py': '2ed74d8e2ffa2470af564fdf9cf97560211c9c1b',
    'model/ipa/ipa_utils.py': '33cf4ccf4adda38707bf368a9ca69489156ebb89',
    'model/ipa/rigid_utils.py': '7ca5e4a573139a3c17e0e39b551b50d214040ceb',
    'model/prior_diff.py': 'd427004484aee8388f3b0eb4c1d4a2bb8eff4565',
    'utils.py': '227f42dc15e0ecf17c4b2b22c2696c5f8f0756c6',
}


def blob_id(payload):
    # This is the Git object-name format, used here only for source identification.
    h = hashlib.sha1(usedforsecurity=False)
    h.update(f'blob {len(payload)}\0'.encode('ascii'))
    h.update(payload)
    return h.hexdigest()


def check_checkout(root, *, allow_modified=False):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Expected a MapDiff checkout directory')
    problems = []
    for relative, expected in EXPECTED_FILES.items():
        path = root / relative
        if not path.is_file():
            # The historical research folder did not copy the upstream license file.
            if relative != 'LICENSE' or not allow_modified:
                problems.append(f'missing {relative}')
            continue
        if not allow_modified:
            payload = path.read_bytes()
            if not relative.endswith('.pt'):
                payload = payload.replace(b'\r\n', b'\n')
            if blob_id(payload) != expected:
                problems.append(f'{relative} differs from the pinned upstream file')
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--weights', type=Path, help='Optional local checkpoint presence check; does not load it')
    parser.add_argument('--dssp', help='Check this named or absolute DSSP executable without executing it')
    parser.add_argument('--allow-modified', action='store_true', help='Check required files without enforcing pinned content')
    args = parser.parse_args(argv)
    try:
        problems = check_checkout(args.checkout, allow_modified=args.allow_modified)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    if args.weights is not None and not args.weights.is_file():
        problems.append('checkpoint file not found')
    if args.dssp is not None and shutil.which(args.dssp) is None:
        problems.append('DSSP executable not found')
    if problems:
        parser.exit(1, '\n'.join(problems) + '\n')
    if args.allow_modified:
        print('Required MapDiff files found; source equivalence was not checked.')
    else:
        print(f'MapDiff core files match upstream {REFERENCE}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
