# BiVGA-Ubi environment setup

The core graph/model workflow targets Python 3.10.18 and PyTorch 2.3.1 (the baseline used in the research environment). The pinned PyG and scientific packages in [requirements.txt](requirements.txt) match the versions used for the local workflow checks. Work from the repository root; an editable package install is not required.

## Core environment (training, inference and graph construction)

```bash
conda create -n bivga python=3.10.18 -y
conda activate bivga
```

**CUDA 12.1** (requires a compatible NVIDIA driver):

```bash
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.3.1+cu121.html
python -m pip install -r requirements.txt
```

**CPU alternative** (suitable for small tests or inference; use `--device cpu`):

```bash
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.3.1+cpu.html
python -m pip install -r requirements.txt
```

Install only one Torch build and the matching compiled PyG extensions. In particular, do **not** mix the 2.2 and 2.3 PyG wheel sets. On Windows use `cmd`/PowerShell with the Conda environment activated; on Linux use Bash. Feature-provider support varies by platform. Use Linux/WSL2 with a suitable GPU for large feature models or packages without Windows wheels.

```bash
python -c "import torch, torch_geometric, torch_scatter; print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available())"
python -m bivga_ubi.catalog list --dataset Homo_Ubi --window 35
python -m unittest discover -s tests -v
```

## Feature environments

The release archives contain split CSVs and classifier checkpoints/history, **not** every residue embedding or PDB. Already computed residue arrays (or the original HDF5 exports) can be reused without installing the upstream feature models. For fresh inference from sequence, see [Embedding_work](Embedding_work/README.md). In all cases pass paths to local weights and keep them out of Git.

| Feature | Provider | Installation notes |
| --- | --- | --- |
| `esmc` (1,152) | ESM C 600M | Use a separate Python 3.10 environment with the provider's matching Torch build and `esm==3.2.0`. Follow [ESM's instructions](https://github.com/Biohub/esm) for obtaining the base weights and satisfying any model access requirements. |
| `esm23b` (2,560) | ESM2 3B, layer 36 | Install Transformers with matching PyTorch. Use a complete local Hugging Face `esm2_t36_3B_UR50D` directory; this CLI path does not use `fair-esm`. |
| `esmif` (512) | ESM-IF1 | Use the `fair-esm==2.0.0` environment with its inverse-folding dependencies (`biotite`, matching Torch/PyG dependencies, and the upstream checkpoint). |
| `mapdiff` (128) | MapDiff EGNN representation | See the [MapDiff integration guide](Embedding_work/MapDiff/README.md) for the pinned external checkout, the compatibility check, the matching local checkpoint, and DSSP (`mkdssp`). Use a compatible, separate Python 3.10+ environment if upstream dependencies conflict with the core `bivga` environment. |
| `efmf` (640) | ESM-IF1 + MapDiff | Generated at graph construction: 512 ESM-IF1 columns followed by 128 MapDiff columns. No separate extraction model. |

Run every `python -m bivga_ubi.features` invocation under the environment for its selected provider, or use `conda run -n <environment> python -m bivga_ubi.features ...`. `sites`, `catalog`, and `download` do not need Torch. Use the core environment for `graphs` and `run`.

For source-based PDB acquisition use the documented AlphaFold DB and ESMFold paths. A current online structure is not guaranteed identical to the historical file used to train the released checkpoint. Keep the exact sequence, PDB/provider version, feature checkpoint and command with each result. Differences in GPU kernels, CUDA, Torch or feature versions can change results, including with a fixed seed.
