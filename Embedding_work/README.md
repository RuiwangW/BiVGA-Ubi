# Per-residue embeddings and structures

The maintained implementations are [`bivga_ubi.fold`](../bivga_ubi/fold.py) for structure acquisition, [`bivga_ubi.structures`](../bivga_ubi/structures.py) for structure validation and selection, and [`bivga_ubi.features`](../bivga_ubi/features.py) for residue embeddings. This directory provides their setup guide and a [MapDiff integration and change record](MapDiff/README.md). It does not contain duplicate feature models, experiment notebooks, or provider-specific deployment scripts.

Run these commands from the repository root after setting up the base environment. `work/sites.csv` is the normalized output of `python -m bivga_ubi.sites`. For example, to prepare candidate lysines from full-length FASTA records:

```sh
python -m bivga_ubi.sites --fasta input/proteins.fasta --all-lysines --output work/sites.csv
```

For labeled sites, provide a table with `--csv` and supply full-length sequences in the table or in a matching FASTA. Site positions are 1-based. A UniProt accession alone does not establish that the sequence or isoform matches an embedding or structure.

## Structures

Prefer the exact structure used for the original embeddings or model run. A local structure directory contains `<Entry>.pdb`; a structure must have one first-model chain matching the **entire** sequence in order, with finite N, CA, C and O coordinates for each residue. Use `--chain A` (or the appropriate single-character ID) when more than one chain matches. Experimental PDBs may have sequence gaps or a different chain and will not be silently trimmed or padded.

If you lack local PDBs, `fold` can look up public AlphaFold DB predictions for UniProt accessions in the `Entry` column. Only accession IDs are sent to the official HTTPS service; sequence matching is done locally. Fragmented or mismatched predictions are not saved as full-length structures.

```sh
python -m bivga_ubi.fold --sites work/sites.csv --structures-dir work/structures --alphafold-db
```

Alternatively, provide a complete, trusted local Hugging Face ESMFold directory containing the tokenizer, configuration and model weights. This mode uses Transformers' `EsmForProteinFolding` with local-only loading; it does not fetch a missing checkpoint. The supported devices are CPU and CUDA. A smaller `--chunk-size` can reduce GPU memory usage by chunking the folding trunk internally; it does not split or stitch protein sequences.

```sh
python -m bivga_ubi.fold --sites work/sites.csv --structures-dir work/esmfold --esmfold-weights models/esmfold_v1 --device cuda --chunk-size 64
```

Both modes write qualifying `<Entry>.pdb` files, verify existing candidates before reusing them and refuse to overwrite a mismatched PDB. Use separate output directories when comparing predictors. Use `--chain` to constrain the selected chain explicitly.

For local AlphaFold DB and ESMFold predictions, you can explicitly reproduce the project's structure preference:

```sh
python -m bivga_ubi.structures select --sites work/sites.csv --alphafold-dir input/alphafold --esmfold-dir input/esmfold --output-dir work/structures --manifest work/structure_sources.tsv
```

For each entry, this selects AlphaFold DB if its mean selected-chain pLDDT is at least 0.70 after division by 100; otherwise it tries a qualifying ESMFold structure. This is **not** a highest-score comparison. The original ESMFold export uses a 0–1 scale; use `--esmfold-scale 100` for an ESMFold export written on the 0–100 scale. Do not apply this selector to experimental temperature factors. Selection records source, chain, normalized mean pLDDT and raw PDB SHA-256. It does not replace a different existing file. To reproduce a published run, reuse its version and structure bytes when available.

## Reuse existing embeddings

For trusted historical exports with one `<Entry>.h5` per protein and pandas key `df`, use `--legacy-dir` instead of `--weights`. Point to the directory containing the files, not a parent with separate species subdirectories.

```sh
python -m bivga_ubi.features --sites work/sites.csv --feature esmc --features-dir work/features --legacy-dir input/legacy/esmc
python -m bivga_ubi.features --sites work/sites.csv --feature esmif --features-dir work/features --structures-dir work/structures --legacy-dir input/legacy/esmif
python -m bivga_ubi.features --sites work/sites.csv --feature mapdiff --features-dir work/features --structures-dir work/structures --legacy-dir input/legacy/mapdiff
```

Use only HDF5 files from a trusted source. For historical structural features, conversion verifies the ordered `ResID` and `Chain` columns and the Cα coordinates against the supplied PDB. This checks alignment, not the original coordinates of every atom. Historical sequence feature tables do not normally contain residue identities: they can only be checked for shape and numeric validity. The resulting JSON records that limitation. Matching accessions and array lengths are not enough to prove identical sequences. Species-level tables, K-site windows, and CLS/EOS/mean-pooled features are not whole-protein residue inputs; do not use them in place of full-length residue arrays.

## Extract from local weights

Use one model family per invocation. These commands **do not download** model weights. Choose `--device cpu`, `--device cuda`, or `--device cuda:N` if automatic selection is unsuitable. The larger models can require substantial memory and GPU time.

| `--feature` | Output channels | Required local model and runtime |
| --- | ---: | --- |
| `esmc` | 1152 | EvolutionaryScale ESM C 600M checkpoint (such as `esmc_600m_2024_12_v0.pth`), EvolutionaryScale `esm` (3.2.0 tested), compatible Torch/Transformers. The default tokenizer uses the installed ESM C vocabulary; `--tokenizer-dir` is an optional local tokenizer directory. |
| `esm23b` | 2560 | A local ESM-2 t36 3B Hugging Face directory with tokenizer, model config and weights; Torch and Transformers. |
| `esmif` | 512 | Trusted local `esm_if1_gvp4_t16_142M_UR50.pt`; Facebook `fair-esm` 2.0.0 with inverse-folding dependencies (including compatible Biotite and Torch/PyG). A matching PDB is required. |
| `mapdiff` | 128 | Trusted local MapDiff checkout and corresponding checkpoint; see below. A matching PDB is required. |

EvolutionaryScale `esm` and Facebook `fair-esm` both import as `esm`. Use **separate Python environments** for ESM C and ESM-IF1, switching environments between commands and reusing the same feature output directory.

```sh
python -m bivga_ubi.features --sites work/sites.csv --feature esmc --features-dir work/features --weights models/esmc_600m_2024_12_v0.pth
python -m bivga_ubi.features --sites work/sites.csv --feature esm23b --features-dir work/features --weights models/esm2_t36_3B_UR50D
python -m bivga_ubi.features --sites work/sites.csv --feature esmif --features-dir work/features --structures-dir work/structures --weights models/esm_if1_gvp4_t16_142M_UR50.pt
```

### MapDiff

Use the [MapDiff integration guide](MapDiff/README.md) to prepare a pinned external checkout and its matching checkpoint. The guide identifies the former research edits and explains how the maintained adapter reads the same layer without changing upstream source. The checkout, checkpoint and DSSP executable are not bundled here.

```sh
python -m bivga_ubi.features --sites work/sites.csv --feature mapdiff --features-dir work/features --structures-dir work/structures --mapdiff-checkout external/MapDiff --weights models/mapdiff_weight.pt --dssp mkdssp --seed 0
```

This runs the checkout's sampler with its inference configuration and averages its per-residue hidden features across the ensemble. It does not export sampled sequences. The checkout and executable paths must be trusted. Pin the checkout, its config, dependencies, checkpoint and source structures for comparable results. On systems without the matching environment, prefer a verified local MapDiff HDF5 export.

### Output and verification

Each command writes `work/features/<feature>/<Entry>.npy` as a finite `float32` array with one row per residue in sequence order, plus an `<Entry>.json` provenance file. If the array already exists, it is checked and reused by default; specify `--overwrite` to replace it. The graph stage builds `efmf` by concatenating `esmif` and `mapdiff` in that order, for 640 channels; do not run a separate `efmf` extractor.

Release-side checks exercised local PDB and HDF5 alignment and conversion against an original matched sample, an ESM C forward pass using a small randomly initialized model, fair-esm's backbone input conversion, and both MapDiff embedding readouts with a synthetic sampler. They did **not** rerun the large pretrained models or establish end-to-end MapDiff checkpoint parity.

## Historical workflow notes

- The original AlphaFold DB launchers staged fixed-version proteome archives. The supported CLI queries a public accession and checks the complete returned chain. Use the original PDBs when their exact release version matters.
- The legacy ESM2 jobs used the same per-residue representation for different site lists, including a missing-entry list. For a new job, pass only the desired rows to the `sites`/`manifest` workflow. ESM C jobs that wrote pooled or site-level tables were separate experiments, not inputs for graph construction.
- The legacy platform-specific runners used private paths, C2Net staging, and in one case Ascend NPU. They are not needed for the maintained CPU/CUDA commands. Do not infer numerical equivalence across folding implementations, precision settings, or device versions.
