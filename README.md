# BiVGA-Ubi

BiVGA-Ubi predicts lysine modification sites using paired sequence and structure graphs. This repository accompanies **A Structure-Aware Graph Network Reveals the Structural Heterogeneity of Lysine Ubiquitination**. The *E. coli* release uses **pupylation**, not ubiquitination.

## Model overview

[![BiVGA-Ubi model architecture: two encoders process paired sequence and structure subgraphs, then fuse and pool their features for site classification.](docs/assets/bivga-ubi-architecture.png)](docs/assets/bivga-ubi-architecture.png)

*BiVGA-Ubi architecture (manuscript Fig. 2a–b). Sequence and structure encoders feed a shared representation for lysine-site classification. Click the figure to enlarge it.*

## Install and obtain the release files

See [Environment_build.md](Environment_build.md) for the CPU and CUDA environments. Data and model artifacts are released separately from the code through the [BiVGA-Ubi Figshare record](https://doi.org/10.6084/m9.figshare.30692366). Use this DOI to find the public file list and cite the **version-specific DOI** of the release you actually use.

| Archive | Contents and local layout |
| --- | --- |
| `Datasets.zip` | Processed site-level CSVs for the CPLM-derived species datasets and the Homo-Ubi and Atlas-Ubi benchmarks, plus separate dbPTM-derived independent tests for fruit fly, mouse, and budding yeast. Extract to `Datasets/`; keep the released training, validation, and test splits unchanged. |
| `*_ubi_models.zip` | Eight archives grouped by species or benchmark, with trained BiVGA-Ubi checkpoints and their training histories. Extract each to `Models_file/<archive_name_without_zip>/`. Keep each checkpoint beside its `history_epoch_train.csv`, which records the corresponding validation threshold. |
| `Figure_work.zip` | Figure-specific numerical source data and analysis materials for **main-text Figures 4–10** and **Supplementary Figures S1–S13**. Download this archive separately from the Figshare record when it is listed in the published version. It is not required for training or prediction. |

The training datasets and classifier checkpoints are **not** stored in Git. The release does not bundle all PDBs or the upstream feature-model checkpoints; see [the feature and structure guide](Embedding_work/README.md) if you need to regenerate model inputs.

```text
Datasets/<dataset>/{train_set,val_set,test_set}.csv
Models_file/<archive_name_without_zip>/VGAE2Cls_<variant>/w<window>_batch128_<basis>/
    checkpoint<epoch>.pth
    history_epoch_train.csv
Topic_tools/                 Original model and graph utilities
Embedding_work/              PDB and feature guide, plus the MapDiff integration notes and checker
bivga_ubi/                   Script entry points and released checkpoint index (paths only)
external/                    Optional third-party checkouts (ignored)
work/                        Local normalized tables, structures, embeddings and graphs (ignored)
runs/                        Local trained models and predictions (ignored)
```

You can download the datasets and model weights manually into that layout, or run the commands below from the repository root. Fetch only the archives you need: the Homo-Ubi model archive alone exceeds 13 GB. The downloader checks the dataset and weight archives pinned to [Figshare v2](https://doi.org/10.6084/m9.figshare.30692366.v2), does **not** fetch `Figure_work.zip`, and does not overwrite existing extracted directories.

```bash
python -m bivga_ubi.download list
python -m bivga_ubi.download fetch --datasets --model-set Homo_Ubi
python -m bivga_ubi.catalog verify --dataset Homo_Ubi
```

Use `--model-set` more than once to fetch multiple groups, and `--root`/`--archive-dir` to select local paths. Do not use `git add -f` on data or model archives.

### Figure source data and reproduction

Extract `Figure_work.zip` outside the clone or under its ignored `work/` directory. Start with `Figure_work/README.md`, keep `shared_data/` beside the figure directories, and follow each figure's README to locate the numerical inputs and analysis scripts. The archive includes plot tables, statistical summaries, selected intermediate arrays and coordinates, figure files, and code for redrawing panels from the archived data.

The seven large per-site inference exports used upstream of Figures 5, 6, S2, and 10e are intentionally omitted. The applicable figure guides explain how to regenerate them from the checkpoints and matching graphs. Use the archived intermediates to redraw the article panels; a fresh stochastic inference run is not guaranteed to reproduce the original numerical arrays or files byte for byte.

## 1. Normalize the published data, or prepare a new protein

**Published datasets.** Preserve the released train/validation/test membership and labels. `--published-dir` also processes the separate dbPTM independent test CSVs without combining them with training data.

```bash
python -m bivga_ubi.sites --published-dir Datasets --output-dir work/sites
python -m bivga_ubi.manifest --sites-dir work/sites/Homo_Ubi --output work/Homo_Ubi/proteins.csv
```

The protein manifest contains one representative K position per unique protein, with blank labels. It is **only for preparing structures, per-residue features, and whole-protein graphs**, not for model training, validation, or testing. The normalized split files retain every original site. Replace `Homo_Ubi` with the dataset you want to run; for an independent set, prepare its own feature manifest with `--sites <independent_test_csv>`.

**New input or missing sequences.** Supply full protein sequences in a FASTA file (`>Entry` or UniProt `sp|accession|...` headers), or explicitly pass `--uniprot ACCESSION` to retrieve that exact accession. A site table can contain `Entry,Position` (one-based) or `Entry_position` (`<Entry>_<Position>`). A `Sequence` column, a matching FASTA record, or a validated UniProt response can resolve the sequence. A single K, or an ambiguous accession, does not identify a protein sequence. If the full sequence cannot be resolved or if the stated position is not K, the script fails rather than synthesizing a sequence or moving the site.

```bash
python -m bivga_ubi.sites --csv inputs/sites.csv --fasta inputs/proteins.fasta --output work/query/sites.csv
python -m bivga_ubi.sites --fasta inputs/proteins.fasta --all-lysines --output work/query/all_k.csv
python -m bivga_ubi.sites --uniprot P04637 --all-lysines --output work/query/p53_k.csv
```

`--all-lysines` generates K **site rows**, not protein sequences. Unannotated candidates have blank `Label`, never `0`; they are usable for inference only. In annotated input, provide `Label`, `Ubiquitination`, or `Pupylation` (`0`/`1`), or set `--label-column`. Do not use an unlabeled dataset as training negatives. For a new cohort, generate and validate your own labeled splits and homology controls before training; dataset normalization does not rerun the paper's homology-filtering protocol.

## 2. Prepare structures and embeddings; build the paired graphs

Use `python -m bivga_ubi.fold` to retrieve full-length AlphaFold DB structures by accession or run ESMFold with local weights. You can also use matching `<Entry>.pdb` files you already have. Follow [Embedding_work/README.md](Embedding_work/README.md) for those commands and for extracting or importing one embedding row per residue. The example uses the **Homo-Ubi GAGVA, ESM C + ESM-IF1, high-pLDDT, window 35** configuration. A protein's PDB chain must match its complete sequence in order and include N, Cα, C and O. Use separate structure/feature/cache directories for different sources. For the high-pLDDT collection, the historical rule prefers sequence-matched AlphaFold DB PDBs with mean pLDDT ≥0.70 on the 0–1 scale, then sequence-matched ESMFold with mean ≥0.70. `alphafoldDB` or `esmfold` variants use the named source, not mixed structures.

With structures in `work/Homo_Ubi/highplddt/pdb/` and array files in `work/Homo_Ubi/highplddt/features/{esmc,esmif}/<Entry>.npy`, run:

```bash
python -m bivga_ubi.graphs --sites work/Homo_Ubi/proteins.csv --features-dir work/Homo_Ubi/highplddt/features --structures-dir work/Homo_Ubi/highplddt/pdb --graph-dir work/Homo_Ubi/highplddt/graphs --features esmc esmif
```

For new queries use `work/query/all_k.csv` (or the specific-site file) in the same extraction and graph-building commands. Sequence whole-protein graphs use self-edges, bidirectional sequence neighbors, and cosine-similarity edges from up to 30 neighbors. Structure graphs use Cα nearest neighbors (up to 30) and distances and displacements for the four backbone atoms. Each selected K defines an induced subgraph with matching nodes in both modalities. `seqbase` uses a clipped sequence window without padding; `strbase` selects nearest Cα positions and returns them in original sequence order. The model runner uses the correct basis and window from its model ID.

[![Two lysine-centered window strategies: select neighboring residues by sequence position or by their spatial distance from the lysine.](docs/assets/lysine-window-selection.png)](docs/assets/lysine-window-selection.png)

*Lysine-centered window selection (from manuscript Fig. 1b). The sequence-based window follows residue order; the structure-based window follows Cα proximity. The selected residues are shared by the two graph modalities.*

To save local graph pairs as files instead of slicing during training/inference:

```bash
python -m bivga_ubi.graphs --sites work/sites/Homo_Ubi/test_set.csv --graph-dir work/Homo_Ubi/highplddt/graphs --local-dir work/Homo_Ubi/highplddt/local --seq-feature esmc --str-feature esmif --basis seqbase --window 35
```

For `esm23b` models prepare ESM2 3B rather than ESM C. For `mapdiff` prepare the 128-column MapDiff output using the [MapDiff integration guide](Embedding_work/MapDiff/README.md); the upstream code is not bundled. For `efmf`, both `esmif` and `mapdiff` arrays must match the **same** PDB; the graph builder concatenates them in that order. Build only the feature modes that you need. Changing the input PDBs or feature providers requires a new cache directory (or an explicit rebuild); do not substitute random or zero embeddings for absent features.

## Manuscript names and local model IDs

The following table maps the manuscript’s model names (Supplementary Table S2) to the local architecture/feature names stored in the release. Replace `<basis>` with `seqbase` for a clipped sequence window centered on K, or `strbase` for the nearest residues by Cα distance to K. This choice determines how the graph window is built, not which feature modality the encoder uses. Not all basis/feature combinations have a released checkpoint; use `catalog list` to check availability.

| Manuscript name | Structure encoder | Sequence features | Structure features | Modality | Local variant name |
| --- | --- | --- | --- | --- | --- |
| `BiVGA-GVP(IFMD)` | GVP-GNN | ESMC-600M | ESM-IF1 + MapDiff | Dual | `VGAE2Cls_GAGV_<basis>_esmc_efmf` |
| `BiVGA-GVP(IF)` | GVP-GNN | ESMC-600M | ESM-IF1 | Dual | `VGAE2Cls_GAGV_<basis>_esmc_esmif` |
| `BiVGA-GVP(MD)` | GVP-GNN | ESMC-600M | MapDiff | Dual | `VGAE2Cls_GAGV_<basis>_esmc_mapdiff` |
| `BiVGA-GVP(ESM2, IFMD)` | GVP-GNN | ESM2-3B | ESM-IF1 + MapDiff | Dual | `VGAE2Cls_GAGV_<basis>_esm23b_efmf` |
| `BiVGA-GVP(ESM2, IF)` | GVP-GNN | ESM2-3B | ESM-IF1 | Dual | `VGAE2Cls_GAGV_<basis>_esm23b_esmif` |
| `BiVGA-GVP(ESM2, MD)` | GVP-GNN | ESM2-3B | MapDiff | Dual | `VGAE2Cls_GAGV_<basis>_esm23b_mapdiff` |
| `BiVGA-Ubi(IFMD)` | EGAT | ESMC-600M | ESM-IF1 + MapDiff | Dual | `VGAE2Cls_GAGVA_<basis>_esmc_efmf` |
| `BiVGA-Ubi(IF)` | EGAT | ESMC-600M | ESM-IF1 | Dual | `VGAE2Cls_GAGVA_<basis>_esmc_esmif` |
| `BiVGA-Ubi(MD)` | EGAT | ESMC-600M | MapDiff | Dual | `VGAE2Cls_GAGVA_<basis>_esmc_mapdiff` |
| `Str-Ubi(IFMD)` | EGAT | — | ESM-IF1 + MapDiff | Structure only | `VGAE2Cls_GVA_<basis>_esmc_efmf` |
| `Str-Ubi(IF)` | EGAT | — | ESM-IF1 | Structure only | `VGAE2Cls_GVA_<basis>_esmc_esmif` |
| `Str-Ubi(MD)` | EGAT | — | MapDiff | Structure only | `VGAE2Cls_GVA_<basis>_esmc_mapdiff` |
| `Seq-Ubi` | — | ESMC-600M | — | Sequence only | `VGAE2Cls_GA_<basis>_esmc_esmif` |

`IFMD` (`efmf` in code) concatenates ESM-IF1 and MapDiff node features in that order. The `esmc` tag in `Str-Ubi` and the `esmif` tag in `Seq-Ubi` are retained in the local names and paired-graph inputs; the unused modality is not encoded by those variants.

A complete CLI ID adds the dataset and run directory and omits the `VGAE2Cls_` prefix. For example, `BiVGA-Ubi(IF)` on Homo-Ubi at window 35 with a sequence-based window is `Homo_Ubi/GAGVA_seqbase_esmc_esmif/w35_batch128_seqbase`. Some variants add a structure-source suffix such as `_Homo_alphafoldDB`, `_esmfold`, or `_highplddt`; `-finetune` at the end of the run directory denotes a fine-tuned checkpoint. Copy the exact ID printed by `catalog list` rather than guessing suffixes.

## 3. Train and predict

`catalog list` enumerates the available architecture, structure source, feature models, window size, and transfer-learning configurations. Copy the ID from the first column or use `--format id`. It does not require the model files to be downloaded.

| Dataset selector | Architectures in the release | Checkpoints |
| --- | --- | ---: |
| `Homo_Ubi` | `GAGVA`, `GAGV`, `GA`, `GVA`; sequence- and structure-center selection variants | 168 |
| `Atlas_Ubi` | `GAGVA`, `GA`, `GVA`; sequence-centered | 98 |
| `Arabidopsis_thaliana` | `GAGVA`; native and fine-tuned | 24 |
| `Drosophila_melanogaster` | `GAGVA`; native and fine-tuned | 24 |
| `Escherichia_coli` | `GAGVA`; native and fine-tuned, task = pupylation | 24 |
| `Mus_musculus` | `GAGVA`; native and fine-tuned | 24 |
| `Rattus_norvegicus` | `GAGVA`; native and fine-tuned | 24 |
| `Saccharomyces_cerevisiae` | `GAGVA`; native and fine-tuned | 24 |

```bash
python -m bivga_ubi.catalog list --dataset Homo_Ubi --family GAGVA --window 35
python -m bivga_ubi.catalog list --dataset Mus_musculus --mode finetune --format id
```

**Train a model from scratch** on the selected dataset, using its labeled training and validation splits. Checkpoints already in `Models_file/` are neither needed for a native run nor overwritten by it. Outputs include `best.pth`, `best.json`, `history_epoch_train.csv`, and `run.json`. `--save-all` also preserves each epoch checkpoint.

```bash
python -m bivga_ubi.run train --model Homo_Ubi/GAGVA_seqbase_esmc_esmif/w35_batch128_seqbase --train-sites work/sites/Homo_Ubi/train_set.csv --val-sites work/sites/Homo_Ubi/val_set.csv --graph-dir work/Homo_Ubi/highplddt/graphs --output runs/homo_if_w35 --device cuda
```

Use a different ID and the corresponding dataset/feature cache to train or evaluate **any** catalog configuration. Transfer runs use the same command with a `-finetune` ID and an explicit `--init-checkpoint` from a compatible model. For example, to initialize a mouse run from the human ESM C + ESM-IF1 model you just trained:

```bash
python -m bivga_ubi.run train --model Mus_musculus/GAGVA_seqbase_esmc_esmif/w35_batch128_seqbase-finetune --train-sites work/sites/Mus_musculus/train_set.csv --val-sites work/sites/Mus_musculus/val_set.csv --graph-dir work/Mus_musculus/highplddt/graphs --init-checkpoint runs/homo_if_w35/best.pth --output runs/mouse_if_w35_transfer --device cuda
```

This is a reproducible initialization example, not a claim that every published fine-tuned weight used this exact initializer. The historical scripts do not encode every hyperparameter, split subset, original feature checkpoint and seed. The CLI uses AdamW, source-style auxiliary losses and dynamic balancing, the validation MCC to select a checkpoint and threshold, and published Atlas/non-Atlas defaults where known. `--epochs`, `--seed`, `--batch-size`, `--learning-rate`, `--weight-decay`, `--lr-factor`, `--[no-]balance`, `--patience`, and `--accumulation-steps` make the choices explicit. Keep test data out of these choices. Atlas uses intentional site-level splits; other released species use protein-level splits. Any structure-specific rerun must use the matching structure/source subset and the same input artifacts as the run being reproduced.

**Predict with the released checkpoint**, or add `--checkpoint runs/homo_if_w35/best.pth` to use the result of your own training:

```bash
python -m bivga_ubi.run predict --model Homo_Ubi/GAGVA_seqbase_esmc_esmif/w35_batch128_seqbase --sites work/sites/Homo_Ubi/test_set.csv --graph-dir work/Homo_Ubi/highplddt/graphs --output runs/homo_if_test.csv --metrics runs/homo_if_test_metrics.json --repeats 10 --device cuda
```

The probability and prediction CSV preserves `Entry_position` and input order for each seed. The original classifier is stochastic even in evaluation, so `--repeats` emits one set per seed rather than averaging scores or selecting the best seed. Thresholds come from the matching validation history or the checkpoint's `best.json`; an explicit `--threshold` must not be chosen on the test set. `--metrics` evaluates labeled rows only; inference also works without labels. Use `--models-root` to point directly at another `Models_file` directory, `--device cpu` for small jobs, and `--threads` to control CPU threading.

## Verification and citation

```bash
python -m unittest discover -s tests -v
python -m bivga_ubi.catalog verify
git check-ignore Datasets/Homo_Ubi/train_set.csv Models_file/example.pth work/example.npy runs/best.pth
```

The complete checkout's catalog includes 410 checkpoints. Verification checks that the release files exist and that each checkpoint epoch matches the first best validation MCC in its adjacent history. A smoke test is not a reproduction of the article's benchmark metrics; bit-identical retraining also requires the original structures, feature caches/versions, random seeds and platform.

Please cite the accompanying paper and the version-specific DOI from the [Figshare record](https://doi.org/10.6084/m9.figshare.30692366) when using its datasets, model weights, or figure materials. Cite the upstream data resources as appropriate. The model implementation is maintained in this GitHub repository. The Figshare DOI identifies the deposited artifacts; it does not identify a frozen release of the full repository. Cite an archived code-release DOI separately when one is available.
