"""Fetch a matching AlphaFold DB PDB, or fold a sequence with local ESMFold weights."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .structures import _write_new_or_matching, read_backbone, read_proteins

_ALPHAFOLD_HOST = "alphafold.ebi.ac.uk"
_ACCESSION = re.compile(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-[1-9][0-9]*)?")


def _require_official(url: str) -> None:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https" or parsed.hostname != _ALPHAFOLD_HOST
        or parsed.username is not None or parsed.password is not None
        or parsed.port not in (None, 443) or parsed.fragment
    ):
        raise ValueError("AlphaFold DB URL must use HTTPS on alphafold.ebi.ac.uk")


class _OfficialRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _require_official(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url: str, *, timeout: float, limit: int, accept: str) -> bytes:
    _require_official(url)
    request = Request(url, headers={"Accept": accept, "User-Agent": "BiVGA-Ubi"})
    with build_opener(_OfficialRedirect()).open(request, timeout=timeout) as response:
        _require_official(response.geturl())
        content = response.read(limit + 1)
    if len(content) > limit:
        raise ValueError("AlphaFold DB response exceeds the download size limit")
    return content


def _predictions(entry: str, sequence: str, timeout: float) -> list[tuple[int, str]]:
    accession = entry.upper()
    if not _ACCESSION.fullmatch(accession):
        raise ValueError("AlphaFold DB mode requires a UniProt accession in the Entry field")
    response = _fetch(
        f"https://{_ALPHAFOLD_HOST}/api/prediction/{accession}",
        timeout=timeout, limit=2 * 1024 * 1024, accept="application/json",
    )
    metadata = json.loads(response)
    if not isinstance(metadata, list):
        raise ValueError("AlphaFold DB did not return its prediction list")
    matches = set()
    for prediction in metadata:
        if not isinstance(prediction, dict) or str(prediction.get("uniprotAccession", "")).upper() != accession:
            continue
        if prediction.get("uniprotSequence") and prediction["uniprotSequence"] != sequence:
            continue
        start, end = prediction.get("uniprotStart"), prediction.get("uniprotEnd")
        if (start is not None and str(start) != "1") or (end is not None and str(end) != str(len(sequence))):
            continue
        url = prediction.get("pdbUrl")
        if not isinstance(url, str):
            continue
        try:
            _require_official(url)
        except ValueError:
            continue
        filename = re.fullmatch(rf"/files/AF-{re.escape(accession)}-F[0-9]+-model_v([0-9]+)\.pdb", urlsplit(url).path)
        if filename:
            matches.add((int(filename.group(1)), url))
    return sorted(matches, reverse=True)


def _validated_write(path: Path, payload: bytes, sequence: str, chain: str | None):
    temporary = None
    try:
        with NamedTemporaryFile(prefix=f".{path.stem}.", suffix=".pdb", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        backbone = read_backbone(temporary, sequence, chain)
        if path.is_symlink():
            raise ValueError(f"refusing to replace a symlink: {path.name}")
        _write_new_or_matching(path, payload)
        return backbone
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _download_prediction(entry: str, sequence: str, path: Path, chain: str | None, timeout: float):
    errors = []
    for version, url in _predictions(entry, sequence, timeout):
        try:
            payload = _fetch(url, timeout=timeout, limit=32 * 1024 * 1024, accept="text/plain, application/octet-stream")
            return _validated_write(path, payload, sequence, chain), f"AlphaFoldDB v{version}"
        except (ValueError, OSError) as exc:
            errors.append(f"v{version}: {exc}")
    detail = "; ".join(errors) or "no full-length public prediction for this accession and sequence"
    raise ValueError(f"no qualifying AlphaFold DB structure ({detail})")


class _ESMFold:
    def __init__(self, weights: Path, device_name: str, chunk_size: int | None, recycles: int | None):
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding

        from .features import _device

        device = _device(torch, device_name)
        self.torch, self.device, self.recycles = torch, device, recycles
        self.tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
        self.model = EsmForProteinFolding.from_pretrained(str(weights), local_files_only=True)
        self.model = self.model.eval().to(device)
        if chunk_size is not None:
            self.model.trunk.set_chunk_size(chunk_size)

    def __call__(self, sequence: str) -> bytes:
        inputs = self.tokenizer(sequence, add_special_tokens=False, return_tensors="pt")
        if tuple(inputs["input_ids"].shape) != (1, len(sequence)):
            raise ValueError("the ESMFold tokenizer must return one token per residue without BOS/EOS")
        with self.torch.inference_mode():
            output = self.model(**inputs.to(self.device), num_recycles=self.recycles)
            pdbs = self.model.output_to_pdb(output)
        if len(pdbs) != 1:
            raise ValueError("ESMFold did not return exactly one predicted structure")
        return pdbs[0].encode("ascii")


def run(args: argparse.Namespace) -> int:
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be positive and finite")
    if args.chunk_size is not None and args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    if args.recycles is not None and args.recycles < 0:
        raise ValueError("--recycles cannot be negative")
    if args.alphafold_db and (args.chunk_size is not None or args.recycles is not None):
        raise ValueError("--chunk-size and --recycles are only for local ESMFold")
    if args.esmfold_weights is not None and not args.esmfold_weights.is_dir():
        raise ValueError("--esmfold-weights must be an existing local Hugging Face model directory")
    proteins = read_proteins(args.sites)
    output = args.structures_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    folding_model = None
    failed = written = cached = 0
    for entry, sequence in proteins.items():
        path = output / f"{entry}.pdb"
        try:
            if path.is_symlink():
                raise ValueError("refusing to reuse a symlink as a cache entry")
            if path.exists():
                try:
                    backbone = read_backbone(path, sequence, args.chain)
                except (ValueError, OSError) as exc:
                    raise ValueError(f"cached file is invalid; use a fresh --structures-dir ({exc})") from exc
                cached += 1
                source = "matching cached PDB"
            elif args.alphafold_db:
                backbone, source = _download_prediction(entry, sequence, path, args.chain, args.timeout)
                written += 1
            else:
                if folding_model is None:
                    try:
                        folding_model = _ESMFold(args.esmfold_weights, args.device, args.chunk_size, args.recycles)
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        raise ValueError(f"unable to load local ESMFold: {exc}") from exc
                backbone = _validated_write(path, folding_model(sequence), sequence, args.chain)
                source = "local ESMFold"
                written += 1
            print(f"{entry}: {source}; chain={backbone.chain!r}; sha256={backbone.pdb_sha256}")
        except (OSError, ValueError, RuntimeError) as exc:
            failed += 1
            print(f"{entry}: {exc}", file=sys.stderr)
            if not args.alphafold_db and folding_model is None and not path.exists():
                break
    print(f"Structures: {written} written, {cached} cached, {failed} failed")
    return int(bool(failed))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=Path, required=True, help="normalized full-length sites CSV")
    parser.add_argument("--structures-dir", type=Path, required=True, help="output/cache for <Entry>.pdb")
    parser.add_argument("--chain", help="optional single-character chain constraint")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--alphafold-db", action="store_true", help="query the public AlphaFold DB using Entry accessions")
    source.add_argument("--esmfold-weights", type=Path, help="local ESMFold Hugging Face directory; no model download")
    parser.add_argument("--timeout", type=float, default=30, help="request timeout in seconds (AlphaFold DB only)")
    parser.add_argument("--device", default="auto", help="local ESMFold device: auto, cpu, cuda or cuda:N")
    parser.add_argument("--chunk-size", type=int, help="optional ESMFold trunk chunk size to reduce memory")
    parser.add_argument("--recycles", type=int, help="override the ESMFold checkpoint's recycle count")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
