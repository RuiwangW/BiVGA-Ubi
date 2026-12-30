"""Download selected archives from the public BiVGA-Ubi Figshare v2 release."""

import argparse
import hashlib
import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from .catalog import DATASET_BY_FOLDER, ROOT


# Official Figshare v2 item 30692366. The MD5 is the archive checksum shown by Figshare.
ARCHIVES = {
    "Datasets": (66849314, 54501564, "4b39a103b81fba91a3ada6fa7c9dcf62"),
    "Arabidopsis_thaliana_ubi_models": (59790422, 367430877, "32935fa1b5ef3eb0654f039df0fc836d"),
    "Drosophila_melanogaster_ubi_models": (59790467, 367830837, "53befe7e395da6c651d532dd8e539dad"),
    "Escherichia_coli_ubi_models": (59974334, 368249366, "2f11b60e37cbda377aa63ce0b15ec3bb"),
    "Mus_musculus_ubi_models": (59974337, 368472626, "762b798b85713acff930ff51be00f605"),
    "Rattus_norvegicus_ubi_models": (59974340, 368168723, "b6ff86da85a91117166cd9e2246d23fe"),
    "Saccharomyces_cerevisiae_ubi_models": (59988083, 366743994, "307fd09dd7565884cc4f758f4042372c"),
    "Atlas_ubi_models": (59989103, 997384324, "153c2420085d08ea71215a5baa76a952"),
    "Homo_sapiens_ubi_models": (59989136, 13483547697, "bd1b7442ae578568df671055b1fdae72"),
}
ARCHIVE_BY_DATASET = {dataset: folder for folder, dataset in DATASET_BY_FOLDER.items()}


@contextmanager
def staging_dir(parent, prefix):
    # On Windows the output needs to inherit the caller's workspace permissions,
    # including when the caller is a confined process with access to that workspace.
    if os.name == "nt":
        path = Path(parent) / (prefix + uuid4().hex)
        path.mkdir(exist_ok=False)
        try:
            yield path
        finally:
            shutil.rmtree(path)
    else:
        with tempfile.TemporaryDirectory(dir=parent, prefix=prefix) as tmp:
            yield Path(tmp)


def digest(handle):
    md5 = hashlib.md5(usedforsecurity=False)
    while block := handle.read(2**20):
        md5.update(block)
    return md5.hexdigest()


def fetch(folder, directory):
    file_id, size, checksum = ARCHIVES[folder]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{folder}.zip"
    if path.exists():
        with path.open("rb") as file:
            if path.stat().st_size != size or digest(file) != checksum:
                raise ValueError(f"Existing archive does not match the release checksum: {path}")
        return path
    with staging_dir(directory, "bivga-download-") as tmp:
        partial = tmp / path.name
        print(f"Downloading {path.name} ({size / 10**6:,.1f} MB)", flush=True)
        with urlopen(f"https://ndownloader.figshare.com/files/{file_id}", timeout=120) as src, partial.open("wb") as out:
            md5 = hashlib.md5(usedforsecurity=False)
            count = 0
            while block := src.read(2**20):
                count += len(block)
                if count > size:
                    raise ValueError(f"Download larger than expected: {path.name}")
                out.write(block)
                md5.update(block)
        if count != size or md5.hexdigest() != checksum:
            raise ValueError(f"Incomplete download or checksum mismatch: {path.name}")
        if path.exists():
            raise FileExistsError(str(path))
        partial.rename(path)
    return path


def archive_parts(info):
    name = info.filename
    parts = PurePosixPath(name).parts
    if (not name or not parts or name.startswith("/") or "\\" in name or ":" in name
            or ".." in parts or stat.S_ISLNK(info.external_attr >> 16)):
        raise ValueError(f"Unsafe member in release archive: {name!r}")
    return parts


def unpack(archive, destination, folder):
    """Accept an archive with a single wrapped directory or flat relative paths."""
    if destination.exists():
        raise FileExistsError(f"Will not overwrite existing {destination}; use --archive-only if needed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zip_file, staging_dir(destination.parent, "bivga-unpack-") as tmp:
        members = [(info, archive_parts(info)) for info in zip_file.infolist()]
        files = [(info, parts) for info, parts in members
                 if not info.is_dir() and parts[0] != "__MACOSX" and parts[-1] != ".DS_Store"]
        if not files:
            raise ValueError(f"Empty archive: {archive}")
        if folder != "Datasets" and all(len(parts) >= 2 and parts[0] == "Models_file" for _, parts in files):
            files = [(info, parts[1:]) for info, parts in files]
        wrapped = all(len(parts) >= 2 and parts[0] == folder for _, parts in files)
        staging = tmp / folder
        staging.mkdir()
        for info, parts in files:
            target = staging.joinpath(*(parts[1:] if wrapped else parts))
            target.parent.mkdir(parents=True, exist_ok=True)
            with zip_file.open(info) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out, length=2**20)
        if folder == "Datasets":
            if not all((staging / dataset / f"{split}_set.csv").is_file()
                       for dataset in ARCHIVE_BY_DATASET for split in ("train", "val", "test")):
                raise ValueError(f"Published split CSVs not found under {archive}")
        elif not any(staging.glob("VGAE2Cls_*/w*/checkpoint*.pth")):
            raise ValueError(f"Published checkpoints not found under {archive}")
        if destination.exists():
            raise FileExistsError(str(destination))
        staging.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Show release files and sizes; no downloads")
    cmd = sub.add_parser("fetch", help="Download only explicitly selected archives")
    cmd.add_argument("--datasets", action="store_true", help="Include Datasets.zip")
    cmd.add_argument("--model-set", action="append", default=[], choices=sorted(ARCHIVE_BY_DATASET))
    cmd.add_argument("--root", type=Path, default=ROOT, help="Destination project directory")
    cmd.add_argument("--archive-dir", type=Path, help="Default: <root>/downloads")
    cmd.add_argument("--archive-only", action="store_true", help="Download and verify without extraction")
    args = parser.parse_args(argv)
    if args.command == "list":
        for filename, (file_id, size, _) in ARCHIVES.items():
            print(f"{filename}.zip\t{size:,} bytes\thttps://ndownloader.figshare.com/files/{file_id}")
        return 0
    folders = (["Datasets"] if args.datasets else []) + [ARCHIVE_BY_DATASET[x] for x in dict.fromkeys(args.model_set)]
    if not folders:
        parser.error("select --datasets and/or one or more --model-set options")
    try:
        for folder in folders:
            destination = args.root / "Datasets" if folder == "Datasets" else args.root / "Models_file" / folder
            if not args.archive_only and destination.exists():
                raise FileExistsError(f"Will not overwrite existing {destination}")
            archive = fetch(folder, args.archive_dir or args.root / "downloads")
            if not args.archive_only:
                unpack(archive, destination, folder)
            print(archive if args.archive_only else destination)
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
