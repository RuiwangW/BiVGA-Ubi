## Environment Installation Guide:

This document provides step-by-step instructions for setting up the Python environment required for this project. The environment uses Python 3.10.18 and includes PyTorch (CUDA 12.1), PyTorch Geometric (PyG), Transformers, and various data science and bioinformatics libraries.

These instructions are compatible with both **Linux** and **Windows**.

### Prerequisites

* [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/) installed on your system.
* An NVIDIA GPU with CUDA 12.1 support (for hardware acceleration).

### Step-by-Step Installation

**1. Create and activate the Conda environment**
First, create a new Conda environment named `topic_rui` with Python 3.10.18, and then activate it.

```bash
conda create --name topic_rui python=3.10.18 -y
conda activate topic_rui

```

**2. Install PyTorch ecosystem (CUDA 12.1)**
Install PyTorch, TorchVision, and TorchAudio. This pulls specifically from the official PyTorch CUDA 12.1 repository.

```bash
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121

```

**3. Install PyTorch Geometric (PyG) dependencies**
Install the necessary C++ extensions for PyTorch Geometric. It is crucial that these wheels exactly match the PyTorch version (`2.3.1`) and CUDA version (`12.1`) installed in the previous step.

```bash
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.3.1+cu121.html

```

**4. Install PyTorch Geometric and Transformers**
Install the core PyG library and Hugging Face Transformers. This command uses the Tsinghua University mirror (`pypi.tuna.tsinghua.edu.cn`) for faster downloading in certain regions.

```bash
pip install torch_geometric transformers -i https://pypi.tuna.tsinghua.edu.cn/simple

```

**5. Install General Scientific and Bioinformatics Dependencies**
Finally, install the remaining dependencies used for data processing, machine learning, and bioinformatics. This is also routed through the Tsinghua mirror to ensure fast and stable downloads.

```bash
pip install numpy==1.26 pandas==2.2.0 tables openi scikit-learn h5py matplotlib biotite seaborn statsmodels tabulate umap-learn imblearn Bio Pyarrow -i https://pypi.tuna.tsinghua.edu.cn/simple

```

---

### Quick Setup Script (All-in-One)

For convenience, you can copy and paste this entire block into your terminal to run the setup uninterrupted:

```bash
conda create --name topic_rui python=3.10.18 -y
conda activate topic_rui

pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.3.1+cu121.html
pip install torch_geometric transformers -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy==1.26 pandas==2.2.0 tables openi scikit-learn h5py matplotlib biotite seaborn statsmodels tabulate umap-learn imblearn Bio Pyarrow -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "Environment 'topic_rui' installed successfully!"

```
