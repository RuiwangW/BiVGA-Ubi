"""Extract one per-residue feature type or migrate trusted local HDF5 files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .structures import Backbone, read_backbone, read_proteins

FEATURE_DIMS = {"esmc": 1152, "esm23b": 2560, "esmif": 512, "mapdiff": 128}
STRUCTURE_FEATURES = frozenset({"esmif", "mapdiff"})
_PDB_COLUMNS = ("Order", "Chain", "ResName", "ResID", "X-CA", "Y-CA", "Z-CA")


def _matrix(values: np.ndarray, feature: str, length: int, *, canonical: bool = False) -> np.ndarray:
    matrix = np.asarray(values)
    shape = (length, FEATURE_DIMS[feature])
    if matrix.shape != shape:
        raise ValueError(f"expected {feature} shape {shape}, got {matrix.shape}")
    if matrix.dtype.kind not in "fiu" or (canonical and matrix.dtype != np.float32):
        raise ValueError(f"invalid {feature} array dtype {matrix.dtype}")
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"nonfinite values in {feature} array")
    return matrix


def read_legacy_hdf(path: Path, feature: str, sequence: str, backbone: Backbone | None) -> np.ndarray:
    """Read a trusted pandas HDF5 /df table without guessing row alignment."""
    import pandas as pd

    frame = pd.read_hdf(path, key="df", mode="r")
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError(f"{path.name}: expected a DataFrame with unique columns at key 'df'")
    if feature in STRUCTURE_FEATURES:
        if backbone is None:
            raise ValueError("migrating structure embeddings requires the matching PDB")
        if tuple(frame.columns[:7]) != _PDB_COLUMNS:
            raise ValueError(f"{path.name}: expected first seven columns {_PDB_COLUMNS}")
        if "".join(frame["ResID"].astype(str)).upper() != sequence:
            raise ValueError(f"{path.name}: HDF5 residue identities do not match the input sequence")
        if not frame["Chain"].fillna("").astype(str).str.strip().eq(backbone.chain).all():
            raise ValueError(f"{path.name}: HDF5 chain does not match PDB chain {backbone.chain!r}")
        if not np.array_equal(frame["Order"], np.arange(1, len(sequence) + 1)):
            raise ValueError(f"{path.name}: HDF5 residue order is not 1..L")
        ca = frame.loc[:, ["X-CA", "Y-CA", "Z-CA"]].to_numpy(dtype=np.float32)
        if ca.shape != backbone.coordinates[:, 1, :].shape or not np.allclose(
            ca, backbone.coordinates[:, 1, :], rtol=0, atol=1e-3,
        ):
            raise ValueError(f"{path.name}: HDF5 C-alpha coordinates do not match the PDB")
        frame = frame.iloc[:, 7:]

    # Historical ESM2 exports use a different naming convention. Keep the
    # stored feature order; for known numbered columns, reject a permutation.
    if any(isinstance(col, str) and col.startswith("feature_") for col in frame.columns):
        if list(frame.columns) != [f"feature_{i}" for i in range(FEATURE_DIMS[feature])]:
            raise ValueError(f"{path.name}: feature columns are not in feature_0..feature_D-1 order")
    return _matrix(frame.to_numpy(), feature, len(sequence))


def _device(torch, name: str):
    name = ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and device.index is not None):
        raise ValueError("--device must be auto, cpu, cuda or cuda:N")
    if device.type == "cuda" and (not torch.cuda.is_available() or (
        device.index is not None and device.index >= torch.cuda.device_count()
    )):
        raise ValueError(f"CUDA device {device} is not available")
    return device


def _residue_tokens(tensor, length: int, dim: int):
    if tensor is None or tuple(tensor.shape) != (1, length + 2, dim):
        raise ValueError(f"expected one BOS, {length} residue tokens, and one EOS")
    return tensor[0, 1:-1].detach().float().cpu().numpy()


def _esmc_tokenizer():
    from esm.utils.constants.esm3 import SEQUENCE_VOCAB
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    # Reuse the installed ESM C vocabulary. The ESM 3.2 tokenizer subclass
    # has read-only special-token attributes that conflict with some compatible
    # Transformers releases; the base fast tokenizer keeps the same IDs.
    ids = {token: idx for idx, token in enumerate(SEQUENCE_VOCAB)}
    tokenizer = Tokenizer(BPE(ids, merges=[], unk_token="<unk>"))
    tokenizer.add_special_tokens(["<cls>", "<pad>", "<mask>", "<eos>", "|"])
    tokenizer.post_processor = TemplateProcessing(
        single="<cls> $A <eos>", special_tokens=[(token, ids[token]) for token in ("<cls>", "<eos>")],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<cls>", cls_token="<cls>", eos_token="<eos>",
        unk_token="<unk>", pad_token="<pad>", mask_token="<mask>", additional_special_tokens=["|"],
    )


def _load_esmc(torch, device, weights: Path, tokenizer_dir: Path | None):
    try:
        from esm.models.esmc import ESMC
        from esm.sdk.api import ESMProtein, LogitsConfig
    except ImportError as exc:
        raise ImportError("ESMC requires EvolutionaryScale esm (not fair-esm); use its own environment") from exc

    if tokenizer_dir is None:
        tokenizer = _esmc_tokenizer()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    model = ESMC(d_model=1152, n_heads=18, n_layers=36, tokenizer=tokenizer, use_flash_attn=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().to(device)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        model = model.to(torch.bfloat16)

    def embed(sequence: str, _backbone: Backbone | None):
        with torch.inference_mode():
            inputs = model.encode(ESMProtein(sequence=sequence))
            outputs = model.logits(inputs, LogitsConfig(sequence=True, return_embeddings=True))
            return _residue_tokens(outputs.embeddings, len(sequence), 1152)

    return embed


def _load_esm23b(torch, device, weights: Path):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(str(weights), local_files_only=True)
    if (model.config.model_type, model.config.hidden_size, model.config.num_hidden_layers) != ("esm", 2560, 36):
        raise ValueError("--weights must point to a local ESM2-3B Hugging Face model directory")
    encoder = model.esm.eval().to(device)

    def embed(sequence: str, _backbone: Backbone | None):
        with torch.inference_mode():
            tokens = tokenizer(sequence, add_special_tokens=True, return_tensors="pt")
            if tokens["input_ids"].shape[1] != len(sequence) + 2:
                raise ValueError("ESM2 tokenizer did not return one token per residue plus BOS/EOS")
            encoded = encoder(**tokens.to(device), return_dict=True)
            return _residue_tokens(encoded.last_hidden_state, len(sequence), 2560)

    return embed


def _load_esmif(torch, device, weights: Path):
    try:
        from esm.inverse_folding.util import CoordBatchConverter
        from esm.pretrained import load_model_and_alphabet_core
    except ImportError as exc:
        raise ImportError("ESM-IF1 requires fair-esm and its inverse_folding dependencies in a separate environment") from exc

    # The historical fair-esm checkpoint contains its argparse model config.
    # This loader is intentionally only for a trusted local checkpoint.
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    model, alphabet = load_model_and_alphabet_core("esm_if1_gvp4_t16_142M_UR50", checkpoint)
    model = model.eval().to(device)
    batch_converter = CoordBatchConverter(alphabet)

    def embed(_sequence: str, backbone: Backbone | None):
        if backbone is None:
            raise ValueError("ESM-IF1 requires a validated PDB backbone")
        with torch.inference_mode():
            coords, confidence, _, _, padding = batch_converter([(backbone.coordinates[:, :3, :], None, None)])
            encoded = model.encoder.forward(
                coords.to(device), padding.to(device), confidence.to(device), return_all_hiddens=False,
            )
            return encoded["encoder_out"][0][1:-1, 0].detach().float().cpu().numpy()

    return embed


def _load_provider(args: argparse.Namespace):
    import torch

    device = _device(torch, args.device)
    if args.feature == "esmc":
        return _load_esmc(torch, device, args.weights, args.tokenizer_dir)
    if args.feature == "esm23b":
        return _load_esm23b(torch, device, args.weights)
    if args.feature == "esmif":
        return _load_esmif(torch, device, args.weights)
    from .mapdiff_adapter import MapDiffEmbedder

    return MapDiffEmbedder(args.mapdiff_checkout, args.weights, device, dssp=args.dssp, seed=args.seed)


def _atomic_write(path: Path, writer: Callable) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _check_cached(path: Path, meta_path: Path, expected: dict, feature: str, length: int) -> None:
    _matrix(np.load(path, allow_pickle=False), feature, length, canonical=True)
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError(f"{meta_path.name}: provenance must be a JSON object")
        for name in ("schema_version", "feature", "entry", "structure_sha256", "chain", "shape"):
            if metadata.get(name) != expected[name]:
                raise ValueError(f"{meta_path.name}: cached {name} differs; use --overwrite or another output directory")
        if metadata.get("sequence_sha256") not in (None, expected["sequence_sha256"]):
            raise ValueError(f"{meta_path.name}: cached sequence differs; use --overwrite or another output directory")


def run(args: argparse.Namespace) -> int:
    feature = args.feature
    if feature in STRUCTURE_FEATURES and args.structures_dir is None:
        raise ValueError(f"{feature} requires --structures-dir with <Entry>.pdb files")
    if args.legacy_dir is not None and not args.legacy_dir.is_dir():
        raise ValueError("--legacy-dir must be a directory with <Entry>.h5 files")
    if args.weights is not None:
        if feature == "esm23b" and not args.weights.is_dir():
            raise ValueError("esm23b --weights must be a local Hugging Face model directory")
        if feature != "esm23b" and not args.weights.is_file():
            raise ValueError("--weights must be a trusted local checkpoint file")
        if feature == "mapdiff" and args.mapdiff_checkout is None:
            raise ValueError("MapDiff extraction requires --mapdiff-checkout")
    if args.tokenizer_dir is not None and (feature != "esmc" or not args.tokenizer_dir.is_dir()):
        raise ValueError("--tokenizer-dir is only for a local ESMC tokenizer directory")

    proteins = read_proteins(args.sites)
    output_dir = args.features_dir / feature
    output_dir.mkdir(parents=True, exist_ok=True)
    provider = None
    written = cached = 0
    for entry, sequence in proteins.items():
        try:
            backbone = None
            if feature in STRUCTURE_FEATURES:
                backbone = read_backbone(args.structures_dir / f"{entry}.pdb", sequence, args.chain)
            target = output_dir / f"{entry}.npy"
            meta_path = output_dir / f"{entry}.json"
            metadata = {
                "schema_version": 1, "feature": feature, "entry": entry,
                "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
                "structure_sha256": backbone.pdb_sha256 if backbone is not None else None,
                "chain": backbone.chain if backbone is not None else None,
                "source": "legacy_hdf5" if args.legacy_dir is not None else "local_model",
                "sequence_validation": "model_input",
                "structure_validation": "model_input" if backbone is not None else None,
                "shape": [len(sequence), FEATURE_DIMS[feature]],
            }
            if target.is_file() and not args.overwrite:
                _check_cached(target, meta_path, metadata, feature, len(sequence))
                cached += 1
                continue
            if args.legacy_dir is not None:
                matrix = read_legacy_hdf(args.legacy_dir / f"{entry}.h5", feature, sequence, backbone)
                if backbone is None:
                    # The sequence HDF5 stores no residue identities.
                    metadata["sequence_sha256"] = None
                    metadata["sequence_validation"] = "shape_only"
                else:
                    # The supplied PDB hash is recorded, but the old feature
                    # metadata only verifies CA coordinates, not every atom.
                    metadata["sequence_validation"] = "legacy_residue_identity"
                    metadata["structure_validation"] = "legacy_chain_and_ca"
            else:
                if provider is None:
                    provider = _load_provider(args)
                matrix = _matrix(provider(sequence, backbone), feature, len(sequence))
            _atomic_write(target, lambda handle: np.save(handle, matrix, allow_pickle=False))
            manifest = (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode("utf-8")
            _atomic_write(meta_path, lambda handle: handle.write(manifest))
            written += 1
        except (ValueError, TypeError, OSError, ImportError, RuntimeError, KeyError) as exc:
            raise ValueError(f"{feature}/{entry}: {exc}") from exc
    print(f"{feature}: {written} written, {cached} cached in {output_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=Path, required=True)
    parser.add_argument("--feature", choices=tuple(FEATURE_DIMS), required=True, help="one model family per invocation")
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--structures-dir", type=Path)
    parser.add_argument("--chain", help="PDB chain (default: unique full-sequence match)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--legacy-dir", type=Path, help="trusted <Entry>.h5 exports (pandas key df)")
    source.add_argument("--weights", type=Path, help="trusted local checkpoint, or ESM2-3B model directory")
    parser.add_argument("--tokenizer-dir", type=Path, help="optional local tokenizer directory for ESMC")
    parser.add_argument("--mapdiff-checkout", type=Path, help="trusted local MapDiff checkout")
    parser.add_argument("--dssp", help="mkdssp executable name or path (MapDiff only)")
    parser.add_argument("--seed", type=int, default=0, help="the MapDiff sampling RNG seed")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--overwrite", action="store_true", help="replace cached outputs explicitly")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
