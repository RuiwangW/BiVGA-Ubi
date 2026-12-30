"""Build a one-row-per-protein manifest for PDB, feature and whole-graph jobs."""

import argparse
import csv
from pathlib import Path

from .sites import read_sites


def proteins(paths):
    manifest = {}
    for path in paths:
        for site in read_sites(path):
            prior = manifest.setdefault(site.entry, site)
            if prior.sequence != site.sequence:
                raise ValueError(f"Conflicting sequences for {site.entry!r}; inputs must use unambiguous Entry IDs")
    return list(manifest.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sites-dir", type=Path, help="Directory with train_set.csv, val_set.csv and test_set.csv")
    source.add_argument("--sites", type=Path, nargs="+", help="One or more normalized site CSVs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = args.sites or [args.sites_dir / f"{split}_set.csv" for split in ("train", "val", "test")]
    try:
        manifest = proteins(paths)
        if not manifest:
            raise ValueError("No protein with a K site found in the supplied CSVs")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Entry", "Sequence", "Position", "Entry_position", "Modification", "Label"])
            for site in manifest:
                # Retain a valid K position for the common input schema, but no labels.
                writer.writerow([site.entry, site.sequence, site.position, site.site_id, "", ""])
        print(f"Wrote {len(manifest)} unique proteins to {args.output}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
