"""Validate local PDB backbones and explicitly select prediction structures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BACKBONE_ATOMS = ("N", "CA", "C", "O")
_RESIDUE_CODES = dict(zip(
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
    "ACDEFGHIKLMNPQRSTVWY",
))
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}


@dataclass(frozen=True)
class Backbone:
    chain: str
    sequence: str
    coordinates: np.ndarray
    residue_ids: tuple[tuple[int, str], ...]
    pdb_sha256: str
    _atom_lines: tuple[str, ...] = field(repr=False)


def _first_model_atoms(pdb: str) -> list[str]:
    atoms = []
    saw_model = False
    for line in pdb.splitlines():
        record = line[:6].strip()
        if record == "MODEL":
            if saw_model or atoms:
                break
            saw_model = True
        elif record == "ENDMDL":
            break
        elif record == "ATOM":
            if len(line) < 54:
                raise ValueError("truncated PDB ATOM coordinate record")
            atoms.append(line)
    return atoms


def _residue_atoms(lines: list[str]) -> dict[str, str]:
    # Blank altloc atoms are shared. Prefer A, otherwise the first nonblank
    # conformer in file order; never mix nonblank conformers in one residue.
    alternatives = [line[16] for line in lines if line[16].strip()]
    preferred = "A" if "A" in alternatives else (alternatives[0] if alternatives else " ")
    chosen = {}
    for line in lines:
        atom, alternate = line[12:16].strip(), line[16]
        if alternate == " " or (alternate == preferred and atom not in chosen):
            chosen[atom] = line
    return chosen


def read_backbone(path: str | Path, sequence: str, chain: str | None = None) -> Backbone:
    """Require a first-model chain matching the complete sequence in file order.

    Coordinates are float32 in (residue, N/CA/C/O, XYZ) order. A blank PDB
    chain or insertion code is represented by an empty string.
    """
    path = Path(path)
    sequence = sequence.strip().upper()
    if not sequence:
        raise ValueError("the reference sequence is empty")
    if chain is not None:
        chain = chain.strip()
        if len(chain) > 1:
            raise ValueError("a PDB chain ID must be one character (or blank)")
    payload = path.read_bytes()
    chains: dict[str, dict[tuple[int, str], list[str]]] = {}
    previous: dict[str, tuple[int, str]] = {}
    for line in _first_model_atoms(payload.decode("ascii", errors="replace")):
        chain_id = line[21].strip()
        if chain is not None and chain_id != chain:
            continue
        residue_id = (int(line[22:26]), line[26].strip())
        residues = chains.setdefault(chain_id, {})
        if residue_id in residues and previous.get(chain_id) != residue_id:
            raise ValueError(f"{path.name}: chain {chain_id!r} repeats residue ID {residue_id}")
        residues.setdefault(residue_id, []).append(line)
        previous[chain_id] = residue_id

    candidates = []
    for chain_id, residues in chains.items():
        selected = [_residue_atoms(lines) for lines in residues.values()]
        names = [next(iter(atoms.values()))[17:20].strip() for atoms in selected]
        reference = "".join(_RESIDUE_CODES.get(name, "X") for name in names)
        if reference != sequence:
            continue
        if any(
            line[17:20].strip() != name
            for name, atoms in zip(names, selected)
            for line in atoms.values()
        ):
            raise ValueError(f"{path.name}: inconsistent residue names in chain {chain_id!r}")
        candidates.append((chain_id, tuple(residues), selected))

    if not candidates:
        raise ValueError(f"{path.name}: no chain matches the full reference sequence (chain={chain!r})")
    if len(candidates) != 1:
        matches = ", ".join(repr(candidate[0]) for candidate in candidates)
        raise ValueError(f"{path.name}: chains {matches} match; specify --chain")
    chain_id, residue_ids, residues = candidates[0]
    coords = np.empty((len(sequence), len(BACKBONE_ATOMS), 3), dtype=np.float32)
    for i, atoms in enumerate(residues):
        for j, name in enumerate(BACKBONE_ATOMS):
            if name not in atoms:
                raise ValueError(f"{path.name}: chain {chain_id!r} residue {residue_ids[i]} lacks {name}")
            line = atoms[name]
            coords[i, j] = [float(line[start:start + 8]) for start in (30, 38, 46)]
    if not np.isfinite(coords).all():
        raise ValueError(f"{path.name}: backbone contains nonfinite coordinates")

    return Backbone(
        chain_id, sequence, coords, residue_ids, hashlib.sha256(payload).hexdigest(),
        tuple(line[:16] + " " + line[17:] for atoms in residues for line in atoms.values()),
    )


def write_chain_pdb(path: str | Path, backbone: Backbone) -> None:
    """Write the already validated chain for tools that otherwise read all chains."""
    text = "HEADER    VALIDATED SINGLE CHAIN\n" + "\n".join(backbone._atom_lines) + "\nTER\nEND\n"
    Path(path).write_text(text, encoding="ascii", newline="\n")


def read_proteins(path: str | Path) -> dict[str, str]:
    """Collapse site rows to one sequence per path-safe, case-unique entry."""
    from .sites import read_sites

    proteins: dict[str, str] = {}
    spelling: dict[str, str] = {}
    for site in read_sites(path):
        entry, sequence = site.entry, site.sequence
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", entry) or entry.endswith("."):
            raise ValueError(f"entry {entry!r} is not a safe filename stem")
        if entry.split(".")[0].upper() in _RESERVED_NAMES:
            raise ValueError(f"entry {entry!r} is a reserved filename")
        if spelling.setdefault(entry.casefold(), entry) != entry:
            raise ValueError(f"entry {entry!r} collides with a differently cased entry")
        if proteins.setdefault(entry, sequence) != sequence:
            raise ValueError(f"entry {entry!r} has more than one sequence")
    if not proteins:
        raise ValueError("the sites file contains no proteins")
    return proteins


def prediction_confidence(backbone: Backbone, scale: float) -> float:
    """Mean selected-chain atom pLDDT; only for files with documented pLDDT."""
    if scale not in (1, 100):
        raise ValueError("pLDDT scale must be 1 or 100")
    values = [float(line[60:66]) for line in backbone._atom_lines]
    if any(not math.isfinite(value) or not 0 <= value <= scale for value in values):
        raise ValueError(f"pLDDT values are invalid for scale {scale:g}")
    return math.fsum(values) / (len(values) * scale)


def _write_new_or_matching(path: Path, contents: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as output:
            output.write(contents)
    except FileExistsError:
        if path.read_bytes() != contents:
            raise ValueError(f"{path} already exists with different contents; use a new output location") from None


def _select_local_predictions(args: argparse.Namespace) -> int:
    if not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be in [0, 1]")
    rows = []
    failures = 0
    for entry, sequence in read_proteins(args.sites).items():
        messages = []
        row = [entry, "", "", "", "", ""]
        for source, directory, scale in (
            ("AlphaFoldDB", args.alphafold_dir, 100),
            ("ESMFold", args.esmfold_dir, args.esmfold_scale),
        ):
            if directory is None:
                continue
            candidate = directory / f"{entry}.pdb"
            try:
                backbone = read_backbone(candidate, sequence, args.chain)
                confidence = prediction_confidence(backbone, scale)
            except (OSError, ValueError) as exc:
                messages.append(f"{source}: {exc}")
                continue
            if confidence < args.threshold:
                messages.append(f"{source}: mean pLDDT {confidence:.6f} below threshold")
                continue
            payload = candidate.read_bytes()
            if hashlib.sha256(payload).hexdigest() != backbone.pdb_sha256:
                raise ValueError(f"{candidate} changed during structure selection")
            _write_new_or_matching(args.output_dir / candidate.name, payload)
            row = [entry, source, backbone.chain, f"{confidence:.8f}", backbone.pdb_sha256, candidate.name]
            break
        else:
            failures += 1
            print(f"{entry}: no qualifying structure ({'; '.join(messages)})", file=sys.stderr)
        rows.append(row)

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(["Entry", "Structure_source", "Chain", "Mean_pLDDT", "PDB_SHA256", "File"])
    writer.writerows(rows)
    _write_new_or_matching(args.manifest, buffer.getvalue().encode("utf-8"))
    print(f"Selected {len(rows) - failures}/{len(rows)} structures; manifest: {args.manifest}")
    return int(bool(failures))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    select = subparsers.add_parser("select", help="prefer qualifying local AlphaFold DB predictions")
    select.add_argument("--sites", type=Path, required=True)
    select.add_argument("--alphafold-dir", type=Path, required=True, help="local AlphaFold DB <Entry>.pdb (pLDDT 0-100)")
    select.add_argument("--esmfold-dir", type=Path, help="optional local ESMFold <Entry>.pdb fallback")
    select.add_argument("--esmfold-scale", type=int, choices=(1, 100), default=1, help="historical ESMFold export uses 1")
    select.add_argument("--chain", help="single PDB chain ID; use an empty string for a blank chain")
    select.add_argument("--threshold", type=float, default=0.7)
    select.add_argument("--output-dir", type=Path, required=True)
    select.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return _select_local_predictions(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
