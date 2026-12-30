"""List released model configurations and validate local Figshare checkpoints."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ROOT / "Models_file"
INDEX = Path(__file__).with_name("checkpoint_catalog.txt")
DATASET_BY_FOLDER = {
    f"{organism}_ubi_models": dataset
    for organism, dataset in (
        ("Homo_sapiens", "Homo_Ubi"), ("Atlas", "Atlas_Ubi"),
        ("Arabidopsis_thaliana", "Arabidopsis_thaliana"),
        ("Drosophila_melanogaster", "Drosophila_melanogaster"),
        ("Escherichia_coli", "Escherichia_coli"),
        ("Mus_musculus", "Mus_musculus"), ("Rattus_norvegicus", "Rattus_norvegicus"),
        ("Saccharomyces_cerevisiae", "Saccharomyces_cerevisiae"),
    )
}
ARCH = re.compile(
    r"VGAE2Cls_(GAGVA|GAGV|GA|GVA)_(seqbase|strbase)_(esmc|esm23b)_"
    r"(esmif|mapdiff|efmf)(?:_(?:Homo_)?(alphafoldDB|esmfold|highplddt))?"
)
RUN = re.compile(r"w([1-9]\d*)_batch([1-9]\d*)_(seqbase|strbase)(-finetune)?")
EPOCH = re.compile(r"checkpoint([1-9]\d*)\.pth")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    dataset: str
    family: str
    basis: str
    seq_feature: str
    str_feature: str
    structure_source: str
    window: int
    batch_size: int
    finetune: bool
    checkpoint: str

    @property
    def label_column(self):
        return "Pupylation" if self.dataset == "Escherichia_coli" else "Ubiquitination"


def parse_checkpoint(relative):
    parts = PurePosixPath(relative).parts
    if len(parts) != 4 or parts[0] not in DATASET_BY_FOLDER:
        raise ValueError(f"Expected <species>_ubi_models/<variant>/<run>/checkpointN.pth: {relative}")
    folder, variant, run, file = parts
    arch, match = ARCH.fullmatch(variant), RUN.fullmatch(run)
    if not arch or not match or not EPOCH.fullmatch(file):
        raise ValueError(f"Unsupported model checkpoint path: {relative}")
    family, basis, seq, structure, source = arch.groups()
    window, batch, run_basis, transferred = match.groups()
    if basis != run_basis or int(window) % 2 == 0:
        raise ValueError(f"Inconsistent window configuration: {relative}")
    dataset = DATASET_BY_FOLDER[folder]
    return ModelSpec(
        f"{dataset}/{variant.removeprefix('VGAE2Cls_')}/{run}", dataset, family, basis, seq,
        structure, source or "highplddt", int(window), int(batch), bool(transferred), relative,
    )


@lru_cache(maxsize=1)
def _index():
    specs = {}
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        model = parse_checkpoint(line)
        if model.id in specs:
            raise ValueError(f"Duplicate released model configuration: {model.id}")
        specs[model.id] = model
    if not specs:
        raise ValueError("The released checkpoint index is empty")
    return specs


def get_model(model_id):
    try:
        return _index()[model_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model ID {model_id!r}; see `python -m bivga_ubi.catalog list`") from exc


def checkpoint_history(checkpoint):
    """Return ordered (epoch, validation MCC, threshold) rows from the adjacent CSV."""
    path = Path(checkpoint).with_name("history_epoch_train.csv")
    history = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"Epoch", "Val_MCC", "best_thr"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing Epoch, Val_MCC or best_thr in {path}")
        epochs = set()
        for row in reader:
            epoch, mcc, threshold = int(row["Epoch"]), float(row["Val_MCC"]), float(row["best_thr"])
            if (epoch in epochs or epoch < 1 or not math.isfinite(mcc)
                    or not -1 <= mcc <= 1 or not 0 <= threshold <= 1):
                raise ValueError(f"Invalid epoch, Val_MCC or best_thr in {path}: {row}")
            epochs.add(epoch)
            history.append((epoch, mcc, threshold))
    if not history:
        raise ValueError(f"Empty training history: {path}")
    return history


def checkpoint_threshold(checkpoint):
    path = Path(checkpoint)
    match = EPOCH.fullmatch(path.name)
    if not match:
        raise ValueError(f"Cannot determine epoch from {path.name}; pass an explicit threshold")
    epoch = int(match[1])
    for item in checkpoint_history(path):
        if item[0] == epoch:
            return item[2]
    raise ValueError(f"No validation threshold for epoch {epoch} beside {path}")


def local_checkpoints(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing model directory: {root}")
    return sorted({
        file.relative_to(root).as_posix()
        for folder in DATASET_BY_FOLDER
        for file in (root / folder).glob("*/*/*.pth")
        if file.is_file()
    })


def check_model(spec, root):
    checkpoint = Path(root) / spec.checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(str(checkpoint))
    epoch = int(EPOCH.fullmatch(checkpoint.name)[1])
    # max is stable for tied values, as in the original history selection.
    best = max(checkpoint_history(checkpoint), key=lambda row: row[1])
    if best[0] != epoch:
        raise ValueError(f"{spec.id}: checkpoint epoch {epoch} does not match best validation epoch {best[0]}")
    return best[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (("list", "List known configurations without downloading anything"),
                              ("verify", "Check local checkpoints and matching validation thresholds")):
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("--dataset", choices=sorted(DATASET_BY_FOLDER.values()))
        cmd.add_argument("--family", choices=("GAGV", "GAGVA", "GA", "GVA"))
        cmd.add_argument("--window", type=int)
        cmd.add_argument("--mode", choices=("native", "finetune"))
        if name == "list":
            cmd.add_argument("--format", choices=("table", "id", "json"), default="table")
        else:
            cmd.add_argument("--models-root", type=Path, default=DEFAULT_MODELS)
    idx = commands.add_parser("index", help="Build an index from an unpacked complete local release")
    idx.add_argument("--models-root", type=Path, default=DEFAULT_MODELS)
    idx.add_argument("--output", type=Path, required=True, help="New text file; never overwrites an existing index")
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            paths = local_checkpoints(args.models_root)
            specs = [parse_checkpoint(path) for path in paths]
            if not specs or len({spec.id for spec in specs}) != len(specs):
                raise ValueError("Expected a release with exactly one checkpoint per configuration")
            for spec in specs:
                check_model(spec, args.models_root)
            with args.output.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write("# Published checkpoint paths relative to Models_file/\n" + "\n".join(paths) + "\n")
            print(f"Indexed {len(specs)} configurations in {args.output}")
            return 0
        specs = [spec for spec in _index().values() if
                 (args.dataset is None or spec.dataset == args.dataset)
                 and (args.family is None or spec.family == args.family)
                 and (args.window is None or spec.window == args.window)
                 and (args.mode is None or spec.finetune == (args.mode == "finetune"))]
        if not specs:
            raise ValueError("No models match the selected filters")
        if args.command == "verify":
            for spec in specs:
                check_model(spec, args.models_root)
            if not any((args.dataset, args.family, args.window, args.mode)):
                extra = set(local_checkpoints(args.models_root)) - {spec.checkpoint for spec in specs}
                if extra:
                    raise ValueError(f"Unexpected released checkpoint paths: {', '.join(sorted(extra))}")
            counts = Counter(spec.dataset for spec in specs)
            print(f"Verified {len(specs)} checkpoints and validation histories: "
                  + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())))
        elif args.format == "id":
            print("\n".join(spec.id for spec in specs))
        elif args.format == "json":
            print(json.dumps([asdict(spec) for spec in specs], indent=2))
        else:
            print("Model ID\tStructure source\tLabel\tCheckpoint under Models_file/")
            for spec in specs:
                print(f"{spec.id}\t{spec.structure_source}\t{spec.label_column}\t{spec.checkpoint}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
