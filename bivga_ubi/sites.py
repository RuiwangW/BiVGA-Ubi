"""Normalize lysine-site tables and enumerate candidate K sites from verified sequences."""

import argparse
import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen


AA = frozenset('ACDEFGHIKLMNPQRSTVWY')
ENTRY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')
ACCESSION = re.compile(r'(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-[1-9][0-9]*)?')
RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'{p}{i}' for p in ('COM', 'LPT') for i in range(1, 10))}
FIELDS = ['Entry', 'Sequence', 'Position', 'Entry_position', 'Modification', 'Label', 'Structure_source']


@dataclass(frozen=True)
class Site:
    entry: str
    sequence: str
    position: int
    label: int | None
    modification: str = ''
    structure_source: str = ''

    @property
    def site_id(self):
        return f'{self.entry}_{self.position}'


def validate_entry(entry):
    if not ENTRY.fullmatch(entry) or entry.endswith('.') or entry.split('.')[0].upper() in RESERVED:
        raise ValueError(f'Invalid Entry ID {entry!r}; a safe, unambiguous protein identifier is required')
    return entry


def normalize_sequence(text):
    seq = ''.join(text.split()).upper()
    if not seq or not set(seq).issubset(AA):
        raise ValueError('Sequence must contain the 20 standard amino-acid letters, without gaps or stop symbols')
    return seq


def fasta_records(lines):
    entry, sequence = None, []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('>'):
            if entry:
                yield entry, normalize_sequence(''.join(sequence))
            header = stripped[1:].split()
            if not header:
                raise ValueError('FASTA record without an ID')
            parts = header[0].split('|')
            entry = validate_entry(parts[1] if len(parts) == 3 and parts[0] in {'sp', 'tr'} else header[0])
            sequence = []
        else:
            if entry is None:
                raise ValueError('FASTA sequence appears before its ID')
            sequence.append(stripped)
    if entry:
        yield entry, normalize_sequence(''.join(sequence))


def fetch_uniprot(entry):
    if not ACCESSION.fullmatch(entry):
        raise ValueError(f'{entry!r} is not a supported UniProt accession')
    with urlopen(f'https://rest.uniprot.org/uniprotkb/{entry}.fasta', timeout=30) as page:
        data = page.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError(f'Unexpectedly large UniProt record for {entry}')
    records = list(fasta_records(io.StringIO(data.decode('utf-8'))))
    if len(records) != 1 or records[0][0] != entry:
        raise ValueError(f'UniProt did not return the exact requested accession {entry}')
    return records[0][1]


def records(path, label_column=None):
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        table = csv.DictReader(handle, delimiter='\t' if path.suffix.lower() in ('.tsv', '.elm', '.txt') else ',')
        fields = table.fieldnames or []
        if not {'Entry', 'Uniprot Accession', 'Entry_position'}.intersection(fields):
            raise ValueError(f'{path}: expected Entry, Uniprot Accession, or Entry_position')
        selected = label_column
        if selected is not None and selected not in fields:
            raise ValueError(f'{path}: requested label column {selected!r} is absent')
        if selected is None:
            native = [name for name in ('Ubiquitination', 'Pupylation') if name in fields]
            if 'Label' in fields:
                selected = 'Label'
            elif len(native) > 1:
                raise ValueError(f'{path}: multiple label columns; specify --label-column')
            elif native:
                selected = native[0]
        for row in table:
            if None in row or None in row.values():
                raise ValueError(f'{path}:{table.line_num}: row does not match the header')
            try:
                entry = (row.get('Entry') or row.get('Uniprot Accession') or '').strip()
                pos = row.get('Position', '').strip()
                site_id = row.get('Entry_position', '').strip()
                if site_id:
                    parts = site_id.rsplit('_', 1)
                    if len(parts) != 2 or (entry and parts[0] != entry) or (pos and parts[1] != pos):
                        raise ValueError('Entry_position disagrees with Entry or Position')
                    entry, pos = parts
                validate_entry(entry)
                if pos and not re.fullmatch(r'[1-9][0-9]*', pos):
                    raise ValueError('Position must be a positive 1-based integer')
                label = row[selected].strip() if selected else ''
                if label not in ('', '0', '1'):
                    raise ValueError('Labels must be 0, 1 or blank')
                if label and not pos:
                    raise ValueError('A site label requires a Position')
                residue = row.get('AA', '').strip().upper()
                if residue and residue != 'K':
                    raise ValueError('Site AA is not K')
                seq_text = row.get('Sequence', '').strip()
                yield (entry, int(pos) if pos else None,
                       normalize_sequence(seq_text) if seq_text else '',
                       int(label) if label else None, row.get('Modification', row.get('Type', '')).strip(),
                       row.get('Structure_source', '').strip())
            except ValueError as exc:
                raise ValueError(f'{path}:{table.line_num}: {exc}') from exc


def prepare(path=None, *, fasta=(), uniprot=(), all_lysines=False, label_column=None, structure_source=''):
    table = list(records(path, label_column)) if path is not None else []
    sequences, sources = {}, {}

    def put(entry, sequence):
        if sequences.setdefault(entry, sequence) != sequence:
            raise ValueError(f'Conflicting sequences for {entry}; supply matching accession/isoform records')

    for source in fasta:
        with Path(source).open(encoding='utf-8-sig') as handle:
            for entry, seq in fasta_records(handle):
                put(entry, seq)
    for entry, _, seq, _, _, source in table:
        if seq:
            put(entry, seq)
        if source and sources.setdefault(entry, source) != source:
            raise ValueError(f'Conflicting structure sources for {entry}')
    for entry in dict.fromkeys(uniprot):
        validate_entry(entry)
        if entry not in sequences:
            put(entry, fetch_uniprot(entry))
    if not all_lysines and not table:
        raise ValueError('No site rows; use --all-lysines to enumerate candidates from a protein sequence')
    annotated = {}
    for entry, pos, _, label, mod, source in table:
        if entry not in sequences:
            raise ValueError(f'No full sequence for {entry}; provide matching --fasta or explicit --uniprot {entry}')
        if pos is None:
            if all_lysines:
                continue
            raise ValueError(f'Missing site Position for {entry}; use --all-lysines to enumerate candidates')
        seq = sequences[entry]
        if pos > len(seq) or seq[pos - 1] != 'K':
            raise ValueError(f'{entry}_{pos} is not a K in the supplied full sequence')
        site = Site(entry, seq, pos, label, mod, source or sources.get(entry, structure_source))
        if site.site_id in annotated:
            raise ValueError(f'Duplicate site {site.site_id}; resolve duplicates before normalization')
        annotated[site.site_id] = site
    if all_lysines:
        candidates = []
        for entry, seq in sequences.items():
            for pos, residue in enumerate(seq, 1):
                if residue == 'K':
                    candidates.append(annotated.get(f'{entry}_{pos}') or
                                      Site(entry, seq, pos, None, structure_source=sources.get(entry, structure_source)))
        result = candidates
    else:
        result = list(annotated.values())
    if not result:
        raise ValueError('No valid lysine sites found')
    return result


def read_sites(path):
    return prepare(path)


def save_sites(sites, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows((s.entry, s.sequence, s.position, s.site_id, s.modification, s.label, s.structure_source)
                         for s in sites)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='CSV or tab-separated site/annotation table')
    parser.add_argument('--fasta', type=Path, action='append', default=[], help='Matching full-length FASTA, repeatable')
    parser.add_argument('--uniprot', action='append', default=[], metavar='ACCESSION', help='Explicitly resolve a missing accession from UniProt (network), repeatable')
    parser.add_argument('--all-lysines', action='store_true', help='Enumerate K sites; sites without annotations remain unlabeled')
    parser.add_argument('--label-column', help='Explicit binary label column, otherwise use Label/Ubiquitination/Pupylation')
    parser.add_argument('--structure-source', default='', help='Optional structure source metadata')
    parser.add_argument('--output', type=Path, help='New normalized CSV')
    parser.add_argument('--published-dir', type=Path, help='Root of the published Datasets folder')
    parser.add_argument('--output-dir', type=Path, help='Destination for normalized published split CSVs')
    args = parser.parse_args(argv)
    try:
        if args.published_dir:
            if not args.output_dir or args.output or args.csv or args.fasta or args.uniprot or args.all_lysines or args.label_column:
                parser.error('--published-dir requires --output-dir and must not be mixed with single-table options')
            paths = sorted(p for p in args.published_dir.glob('*/*.csv') if p.name in
                           ('train_set.csv', 'val_set.csv', 'test_set.csv') or p.name.startswith('independent_test_'))
            if not paths:
                raise ValueError('No published split tables found')
            destinations = [args.output_dir / p.relative_to(args.published_dir) for p in paths]
            for target in destinations:
                if target.exists():
                    raise FileExistsError(str(target))
            for source, target in zip(paths, destinations):
                sites = prepare(source, structure_source=args.structure_source)
                save_sites(sites, target)
                print(f'{target}: {len(sites):,} sites')
        else:
            if not args.output or args.output_dir:
                parser.error('single-table mode requires --output')
            sites = prepare(args.csv, fasta=args.fasta, uniprot=args.uniprot, all_lysines=args.all_lysines,
                            label_column=args.label_column, structure_source=args.structure_source)
            save_sites(sites, args.output)
            print(f'{args.output}: {len(sites):,} sites ({sum(s.label is None for s in sites):,} unlabeled)')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
