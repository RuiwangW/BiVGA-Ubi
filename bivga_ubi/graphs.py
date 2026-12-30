"""Build and load the residue graphs used by BiVGA-Ubi."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import pickle
import re
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from .sites import Site


FEATURE_DIMS = {"esmc": 1152, "esm23b": 2560, "esmif": 512, "mapdiff": 128, "efmf": 640}
SEQUENCE_FEATURES = ("esmc", "esm23b")
STRUCTURE_FEATURES = ("esmif", "mapdiff", "efmf")
BASIS = ("seqbase", "strbase")
GLOBAL_K = 30
_ALIASES = {"esm2": "esm23b", "esm2-3b": "esm23b", "esmif1": "esmif", "esm-if1": "esmif"}
_ENTRY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}


def _feature(name):
    name = name.lower().removeprefix("graph_")
    name = _ALIASES.get(name, name)
    if name not in FEATURE_DIMS:
        raise ValueError(f"unknown feature {name!r}; choose from {', '.join(FEATURE_DIMS)}")
    return name


def _features_pair(seq_feature, str_feature):
    seq, struc = _feature(seq_feature), _feature(str_feature)
    if seq not in SEQUENCE_FEATURES or struc not in STRUCTURE_FEATURES:
        raise ValueError("select one sequence feature (esmc/esm23b) and one structure feature (esmif/mapdiff/efmf)")
    return seq, struc


def _graph_path(root, feature, entry):
    if not _ENTRY.fullmatch(entry) or entry.endswith(".") or entry.split(".")[0].upper() in _RESERVED_NAMES:
        raise ValueError(f"Entry {entry!r} is not a safe graph filename")
    return Path(root) / f"graph_{feature}" / f"{entry}.pt"


def build_sequence_graph(features, sequence, k=GLOBAL_K):
    """Residue self-loops, sequence neighbours, and positive cosine top-k edges."""
    import torch
    from torch.nn.functional import normalize

    x = torch.as_tensor(features, dtype=torch.float32, device="cpu").contiguous()
    n = len(sequence)
    if n < 1 or x.ndim != 2 or x.shape[0] != n or x.shape[1] < 1 or not torch.isfinite(x).all():
        raise ValueError("sequence features must be finite and have shape (len(sequence), feature_dim)")
    if not isinstance(k, int) or isinstance(k, bool) or k < 0:
        raise ValueError("k must be a non-negative integer")
    normed = normalize(x, dim=1)
    similarity = normed @ normed.T

    nodes = torch.arange(n, dtype=torch.long)
    loops = torch.stack((nodes, nodes))
    src = torch.cat((nodes[:-1], nodes[1:]))
    dst = torch.cat((nodes[1:], nodes[:-1]))
    adjacent = torch.stack((src, dst))
    adjacent_weight = similarity[src, dst]

    similarity.fill_diagonal_(float("-inf"))
    similarity[src, dst] = float("-inf")
    k = min(k, max(0, n - 1))
    values, neighbour = similarity.topk(k, dim=1)
    center = nodes.repeat_interleave(k)
    neighbour = neighbour.flatten()
    semantic = torch.cat((torch.stack((neighbour, center)), torch.stack((center, neighbour))), dim=1)
    weight = values.flatten().repeat(2)
    positive = weight > 0
    return {
        "x": x,
        "edge_index": torch.cat((loops, adjacent, semantic[:, positive]), dim=1),
        "edge_attr": torch.cat((torch.ones(n), adjacent_weight, weight[positive])),
        "edge_type": torch.cat((
            torch.zeros(n, dtype=torch.long),
            torch.ones(src.numel(), dtype=torch.long),
            torch.full((int(positive.sum()),), 2, dtype=torch.long),
        )),
        "sequence": sequence,
    }


def _structure_edges(node_v, k):
    import torch

    n = len(node_v)
    ca = node_v[:, 1, :].contiguous()
    distances = torch.cdist(ca, ca)
    distances.fill_diagonal_(float("inf"))
    k = min(k, max(0, n - 1))
    _, neighbour = distances.topk(k, dim=1, largest=False)
    center = torch.arange(n, dtype=torch.long).repeat_interleave(k)
    neighbour = neighbour.flatten()
    forward = torch.stack((neighbour, center))
    reverse = torch.stack((center, neighbour))
    # As in the study implementation, reciprocal selections keep their repeated edges.
    edge_index = torch.cat((forward, reverse), dim=1)
    edge_v = node_v[edge_index[1]] - node_v[edge_index[0]]
    return edge_index, torch.linalg.vector_norm(edge_v, dim=-1), edge_v


def build_structure_graph(features, backbone, sequence, k=GLOBAL_K):
    """C-alpha top-k graph; vector features use the N, CA, C, O order."""
    import torch

    node_s = torch.as_tensor(features, dtype=torch.float32, device="cpu").contiguous()
    node_v = torch.as_tensor(backbone, dtype=torch.float32, device="cpu").contiguous()
    n = len(sequence)
    if n < 1 or node_s.ndim != 2 or node_s.shape[0] != n or node_s.shape[1] < 1:
        raise ValueError("structure features must have shape (len(sequence), feature_dim)")
    if node_v.shape != (n, 4, 3) or not torch.isfinite(node_s).all() or not torch.isfinite(node_v).all():
        raise ValueError("structure features must be finite with N, CA, C, O coordinates of shape (len(sequence), 4, 3)")
    if not isinstance(k, int) or isinstance(k, bool) or k < 0:
        raise ValueError("k must be a non-negative integer")
    edge_index, edge_s, edge_v = _structure_edges(node_v, k)
    return {
        "node_s": node_s,
        "node_v": node_v,
        "edge_index": edge_index,
        "edge_attr_s": edge_s,
        "edge_attr_v": edge_v,
        "sequence": sequence,
    }


def _load_global(path, sequence, structure):
    import torch

    try:
        graph = torch.load(path, weights_only=True, map_location="cpu")
    except (ValueError, OSError, RuntimeError, TypeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"cannot read graph cache {path}: {exc}") from exc
    if not isinstance(graph, dict) or graph.get("sequence") != sequence:
        raise ValueError(f"{path}: cached full sequence does not match the site CSV")

    n = len(sequence)
    edges = graph.get("edge_index")
    if (not isinstance(edges, torch.Tensor) or edges.ndim != 2 or edges.shape[0] != 2
            or edges.dtype != torch.long or (edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= n))):
        raise ValueError(f"{path}: invalid edge_index; expected in-range long tensor [2,E]")
    e = edges.shape[1]
    required = (
        {"node_s": (n, None), "node_v": (n, 4, 3), "edge_attr_s": (e, 4), "edge_attr_v": (e, 4, 3)}
        if structure else {"x": (n, None), "edge_attr": (e,)}
    )
    for key, shape in required.items():
        value = graph.get(key)
        if (not isinstance(value, torch.Tensor) or value.ndim != len(shape) or not value.is_floating_point()
                or any(actual != expected if expected is not None else not actual
                       for actual, expected in zip(value.shape, shape)) or not torch.isfinite(value).all()):
            raise ValueError(f"{path}: invalid {key}; expected finite floating tensor {shape}")
    if not structure:
        edge_type = graph.get("edge_type")
        if (not isinstance(edge_type, torch.Tensor) or edge_type.shape != (e,) or edge_type.dtype != torch.long
                or (edge_type.numel() and (int(edge_type.min()) < 0 or int(edge_type.max()) > 2))):
            raise ValueError(f"{path}: invalid edge_type; expected long tensor [E] with values 0, 1 or 2")
    return graph


def window_indices(position, window, n, basis="seqbase", coordinates=None):
    """Return sorted absolute zero-based indices, always including the target K."""
    import torch

    if not 1 <= position <= n:
        raise ValueError(f"position {position} is outside 1..{n}")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1 or window % 2 != 1:
        raise ValueError("window must be a positive odd integer")
    center = position - 1
    if basis == "seqbase":
        flank = (window - 1) // 2
        return torch.arange(max(0, center - flank), min(n, center + flank + 1))
    if basis != "strbase":
        raise ValueError("basis must be seqbase or strbase")
    if coordinates is None or coordinates.shape != (n, 4, 3):
        raise ValueError("strbase needs aligned backbone coordinates [L,4,3]")
    if window >= n:
        return torch.arange(n)
    ca = coordinates[:, 1]
    distance = ((ca - ca[center]) ** 2).sum(dim=1)
    distance[center] = -1
    return distance.topk(window, largest=False).indices.sort().values


def _local_graph(graph, indices, site, structure, window, basis):
    import torch
    from torch_geometric.data import Data

    source, target = graph["edge_index"]
    remap = torch.full((len(site.sequence),), -1, dtype=torch.long)
    remap[indices] = torch.arange(len(indices))
    keep = (remap[source] >= 0) & (remap[target] >= 0)
    data = {
        "edge_index": remap[graph["edge_index"][:, keep]],
        "entry": site.entry,
        "site_id": site.site_id,
        "position": site.position,
        "base0_indices": indices.clone(),
        "base1_indices": indices + 1,
        "center_index": int((indices == site.position - 1).nonzero().item()),
        "window": window,
        "basis": basis,
        "num_nodes": len(indices),
    }
    if structure:
        data.update(
            x=(graph["node_s"][indices], graph["node_v"][indices]),
            edge_attr=(graph["edge_attr_s"][keep], graph["edge_attr_v"][keep]),
        )
    else:
        data.update(x=graph["x"][indices], edge_attr=graph["edge_attr"][keep], edge_type=graph["edge_type"][keep])
    return Data(**data)


def _record_sequences(sites):
    proteins = {}
    sources = {}
    spelling = {}
    for site in sites:
        if site.site_id != f"{site.entry}_{site.position}":
            raise ValueError(f"{site.site_id!r}: expected Entry_position {site.entry}_{site.position}")
        if not 1 <= site.position <= len(site.sequence) or site.sequence[site.position - 1] != "K":
            raise ValueError(f"{site.site_id}: Position must identify K in the full sequence")
        if spelling.setdefault(site.entry.casefold(), site.entry) != site.entry:
            raise ValueError(f"{site.entry}: graph filenames must not differ only in case")
        if proteins.setdefault(site.entry, site.sequence) != site.sequence:
            raise ValueError(f"{site.entry}: conflicting sequences cannot share a graph cache key")
        source = getattr(site, "structure_source", None)
        if source and sources.setdefault(site.entry, source) != source:
            raise ValueError(f"{site.entry}: conflicting structure sources; use separate graph roots")
    return proteins, sources


class PairDataset:
    """Order-preserving site dataset with a bounded per-process global-graph cache."""

    def __init__(self, sites, graph_dir, seq_feature, str_feature, window, basis, *, cache_size=16):
        if isinstance(sites, (str, Path)):
            from .sites import read_sites

            sites = read_sites(sites)
        self.sites = list(sites)
        self.seq_feature, self.str_feature = _features_pair(seq_feature, str_feature)
        self.graph_dir = Path(graph_dir)
        if not isinstance(window, int) or isinstance(window, bool) or window < 1 or window % 2 != 1:
            raise ValueError("window must be a positive odd integer")
        if basis not in BASIS:
            raise ValueError("basis must be seqbase or strbase")
        if not isinstance(cache_size, int) or cache_size < 0:
            raise ValueError("cache_size must be a non-negative integer")
        self.window, self.basis, self.cache_size = window, basis, cache_size
        self._cache = OrderedDict()
        proteins, self._sources = _record_sequences(self.sites)
        for entry in proteins:
            for feature in (self.seq_feature, self.str_feature):
                path = _graph_path(self.graph_dir, feature, entry)
                if not path.is_file():
                    raise FileNotFoundError(f"missing {feature} graph for {entry}: {path}")

    def __len__(self):
        return len(self.sites)

    def _pair(self, site):
        if site.entry in self._cache:
            pair = self._cache.pop(site.entry)
        else:
            seq_path = _graph_path(self.graph_dir, self.seq_feature, site.entry)
            str_path = _graph_path(self.graph_dir, self.str_feature, site.entry)
            seq = _load_global(seq_path, site.sequence, structure=False)
            struc = _load_global(str_path, site.sequence, structure=True)
            expected_source = self._sources.get(site.entry)
            actual_source = struc.get("structure_source")
            if expected_source and actual_source and expected_source != actual_source:
                raise ValueError(f"{str_path}: structure source {actual_source!r} != site source {expected_source!r}")
            pair = seq, struc
        if self.cache_size:
            self._cache[site.entry] = pair
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return pair

    def __getitem__(self, index):
        site = self.sites[index]
        seq, struc = self._pair(site)
        indices = window_indices(site.position, self.window, len(site.sequence), self.basis, struc["node_v"])
        return (
            _local_graph(seq, indices, site, False, self.window, self.basis),
            _local_graph(struc, indices, site, True, self.window, self.basis),
            site.label,
        )


def _read_feature(root, feature, entry, sequence, sequence_sha, backbone=None):
    import numpy as np

    path = Path(root) / feature / f"{entry}.npy"
    encoded = path.read_bytes()
    try:
        matrix = np.load(BytesIO(encoded), allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"{path}: cannot read a non-pickled NPY array: {exc}") from exc
    shape = (len(sequence), FEATURE_DIMS[feature])
    if not isinstance(matrix, np.ndarray) or matrix.shape != shape or matrix.dtype.kind != "f":
        if hasattr(matrix, "close"):
            matrix.close()
        raise ValueError(f"{path}: expected a floating residue feature matrix of shape {shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{path}: residue embeddings must be finite float32 values")

    sidecar = path.with_suffix(".json")
    provenance = {"array_sha256": hashlib.sha256(encoded).hexdigest(), "sidecar": False}
    if sidecar.is_file():
        try:
            declared = json.loads(sidecar.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{sidecar}: invalid embedding provenance JSON") from exc
        expected = {"schema_version": 1, "feature": feature, "entry": entry, "shape": list(shape)}
        if backbone is not None:
            expected.update(structure_sha256=backbone.pdb_sha256, chain=backbone.chain)
        else:
            expected.update(structure_sha256=None, chain=None)
        if not isinstance(declared, dict):
            raise ValueError(f"{sidecar}: expected a JSON object")
        for key, actual in expected.items():
            if key not in declared or declared[key] != actual:
                raise ValueError(f"{sidecar}: {key} {declared.get(key)!r} does not match {actual!r}")
        if "sequence_sha256" not in declared or declared["sequence_sha256"] not in (None, sequence_sha):
            raise ValueError(f"{sidecar}: sequence_sha256 does not match the full CSV sequence")
        provenance.update(
            sidecar=True,
            sequence_sha256=declared["sequence_sha256"],
            structure_sha256=declared["structure_sha256"],
            chain=declared["chain"],
        )
    return matrix, provenance


def _atomic_save(payload, path):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_global_graphs(
    sites, features_dir, structures_dir, graph_dir, *, features=tuple(FEATURE_DIMS),
    chain=None, structure_source=None, overwrite=False,
):
    """Make or reuse full-protein tensors, checking sequence/PDB/input provenance."""
    import numpy as np
    import torch

    features = tuple(dict.fromkeys(_feature(name) for name in features))
    if not features:
        raise ValueError("select at least one feature")
    need_structure = any(feature in STRUCTURE_FEATURES for feature in features)
    if need_structure and structures_dir is None:
        raise ValueError("--structures-dir is required for esmif, mapdiff or efmf")
    if need_structure:
        from .structures import read_backbone

    proteins, sources = _record_sequences(sites)
    if not proteins:
        raise ValueError("the site table contains no proteins")
    built = reused = 0
    for entry, sequence in proteins.items():
        paths = {name: _graph_path(graph_dir, name, entry) for name in features}
        sequence_sha = hashlib.sha256(sequence.encode("ascii")).hexdigest()
        backbone = None
        source = sources.get(entry)
        if source and structure_source and source != structure_source:
            raise ValueError(f"{entry}: site structure source {source!r} differs from {structure_source!r}")
        if need_structure:
            pdb = Path(structures_dir) / f"{entry}.pdb"
            backbone = read_backbone(pdb, sequence, chain)

        inputs = {}
        plans = []
        for feature in features:
            structure = feature in STRUCTURE_FEATURES
            required = ("esmif", "mapdiff") if feature == "efmf" else (feature,)
            for part in required:
                if part not in inputs:
                    inputs[part] = _read_feature(
                        features_dir, part, entry, sequence, sequence_sha, backbone if structure else None,
                    )
            metadata = {
                "graph_schema_version": 1,
                "entry": entry,
                "feature": feature,
                "knn_k": GLOBAL_K,
                "sequence_sha256": sequence_sha,
                "feature_inputs": {part: inputs[part][1] for part in required},
            }
            if structure:
                metadata.update(
                    structure_sha256=backbone.pdb_sha256,
                    chain=backbone.chain,
                    structure_source=source or structure_source,
                )
            path = paths[feature]
            if path.exists() and not overwrite:
                previous = _load_global(path, sequence, structure=structure)
                node_features = previous["node_s" if structure else "x"]
                if (node_features.shape[1] != FEATURE_DIMS[feature]
                        or any(previous.get(key) != value for key, value in metadata.items())):
                    raise ValueError(f"{path}: cache does not match current inputs; choose another graph root or --overwrite")
                reused += 1
            else:
                plans.append((feature, path, structure, required, metadata))

        str_template = None
        for feature, path, structure, required, metadata in plans:
            matrix = (np.concatenate([inputs[name][0] for name in required], axis=1)
                      if feature == "efmf" else inputs[required[0]][0])
            if structure and str_template is None:
                str_template = build_structure_graph(matrix, backbone.coordinates, sequence)
                graph = str_template.copy()
            elif structure:
                graph = {**str_template, "node_s": torch.from_numpy(matrix)}
            else:
                graph = build_sequence_graph(matrix, sequence)
            _atomic_save({**graph, **metadata}, path)
            built += 1
    return built, reused


def write_local_graphs(dataset, local_dir):
    """Write one weights-only-loadable pair per site, preserving unknown labels."""
    folder = (
        Path(local_dir) / dataset.basis / f"window_size_{dataset.window}"
        / f"{dataset.seq_feature}__{dataset.str_feature}"
    )
    count = 0
    for index, site in enumerate(dataset.sites):
        seq, struc, target = dataset[index]
        path = folder / f"{site.site_id}.pt"
        _atomic_save({"sequence_graph": seq.to_dict(), "structure_graph": struc.to_dict(), "label": target}, path)
        count += 1
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", "--csv", type=Path, required=True, help="CSV of verified lysine sites")
    parser.add_argument("--features-dir", type=Path, help="root with FEATURE/Entry.npy and optional JSON provenance")
    parser.add_argument("--structures-dir", type=Path, help="root with matching Entry.pdb files")
    parser.add_argument("--graph-dir", type=Path, required=True, help="output or existing root with graph_FEATURE/Entry.pt")
    parser.add_argument("--features", nargs="+", default=tuple(FEATURE_DIMS), metavar="FEATURE",
                        help="global features to build: esmc esm23b esmif mapdiff efmf (default: all)")
    parser.add_argument("--chain", help="PDB chain ID if multiple chains match the full sequence")
    parser.add_argument("--structure-source", help="optional structure provenance if not supplied in the sites CSV")
    parser.add_argument("--overwrite", action="store_true", help="replace full-graph caches rather than require matching provenance")
    parser.add_argument("--local-dir", type=Path, help="optional output root for materialized local pairs")
    parser.add_argument("--seq-feature", default="esmc", help="sequence feature for local pairs (default: esmc)")
    parser.add_argument("--str-feature", default="esmif", help="structure feature for local pairs (default: esmif)")
    parser.add_argument("--window", type=int, default=21, help="positive odd local window size (default: 21)")
    parser.add_argument("--basis", choices=BASIS, default="seqbase", help="local nodes by sequence or C-alpha distance")
    args = parser.parse_args(argv)
    if args.features_dir is None and args.local_dir is None:
        parser.error("set --features-dir to build global graphs or --local-dir to export pairs from existing graphs")
    if args.features_dir is None and (args.structures_dir is not None or args.chain is not None or args.overwrite):
        parser.error("--structures-dir, --chain, and --overwrite apply only to global graph construction")

    try:
        from .sites import read_sites

        sites = read_sites(args.sites)
        if not sites:
            raise ValueError("the site table contains no lysine sites")
        if args.features_dir is not None:
            built, reused = build_global_graphs(
                sites, args.features_dir, args.structures_dir, args.graph_dir, features=args.features,
                chain=args.chain, structure_source=args.structure_source, overwrite=args.overwrite,
            )
            print(f"Global graphs: {built} built, {reused} reused in {args.graph_dir}")
        if args.local_dir is not None:
            dataset = PairDataset(sites, args.graph_dir, args.seq_feature, args.str_feature, args.window, args.basis)
            count = write_local_graphs(dataset, args.local_dir)
            print(f"Local graphs: {count} {args.basis} pairs in {args.local_dir}")
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"graphs: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
