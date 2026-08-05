# KITE


---

**KITE — Knowledge-Infused Transformer Encoder for molecular property prediction**

Predicting molecular properties with AI is a transformative approach, but the effectiveness of such models depends heavily on the quality of the molecular representation. Graph Neural Networks (GNNs) combined with Self-Supervised Learning (SSL) have achieved considerable success, yet they remain limited in their ability to capture long-range interactions and to integrate fundamental chemical information such as atomic period, group, and orbital hybridization.

KITE addresses these limitations by leveraging the Transformer architecture, which is well suited to processing long-range dependencies, and integrating fundamental chemical information directly into its input features. The model is built around the **Bond-Edge Attention Model (BEAM)** architecture to represent information carried by chemical bonds. The principal design change lies in the atomic features: one-hot encoding is replaced by atom identification based on **periodic-table period and group**, while the hybridization state is represented by a **five-component vector derived from Valence Shell Electron Pair Repulsion (VSEPR) theory**.

KITE was pre-trained with a **Knowledge-Guided Pre-training Strategy (KPS)** on 965,812 molecules from ChEMBL29, then fine-tuned on eleven benchmark datasets — nine drawn from MoleculeNet together with Estrogen and MetStab. Performance was evaluated with ROC-AUC and RMSE, alongside a data-contamination analysis based on canonical SMILES.

| | KITE (ours) | KPGT |
|---|---|---|
| 8 classification tasks — avg. ROC-AUC ↑ | **0.854** | 0.843 |
| 3 regression tasks — avg. RMSE ↓ | **1.020** | 1.175 |
| Exact-molecule contamination ↓ | **24.9%** | 86.9% |

These results show that chemically informed atom and bond features can support competitive molecular property prediction with a comparatively small pre-training corpus — less than half the size of the one used by KPGT.

<!-- Gợi ý chèn hình: figure tổng quan pipeline (Figure 1 trong bài) -->
<p align="center">
  <img src="KITE-Model.pdf" width="850">
</p>

## Key features

- **Chemistry-aware atom features** — period/group encoding + VSEPR five-component hybridization vector.
- **Bond-centered triplet representation** — molecular line-graph tokens carrying `(atom, bond, atom)` context.
- **Knowledge-guided pre-training (KPS)** — three joint objectives: masked-triplet classification, RDKit fingerprint reconstruction (512 bits), and molecular-descriptor regression (200 descriptors).
- **Scaffold-aware pre-training corpus** — 965,812 ChEMBL29 molecules, at most 3 per Bemis–Murcko scaffold, which reduces train/test contamination.
- **11 downstream benchmarks** — nine MoleculeNet datasets plus Estrogen and MetStab (8 classification + 3 regression), with scaffold and UMAP-based splits.
- **Extra evaluation metrics** — ROC-AUC plus MCC and Average Precision for imbalanced classification.
- **Feature extraction mode** — export pre-trained 2304-d molecular embeddings for any custom dataset.

## Repository structure

```
KITE/
├── KGGraph/                     # chemical feature engineering
│   ├── Data/feature/            # periodic table, period/group, bond dictionaries
│   ├── KGGChem/                 # atom / bond / hybridization (VSEPR) utilities
├── src/
│   ├── data/                    # featurizer, collators, datasets, descriptors
│   │   └── period_group_config.py
│   ├── model/light.py           # BEAM / LiGhT graph transformer
│   ├── trainer/                 # pre-train & fine-tune trainers, evaluator, scheduler
│   └── model_config.py          # model hyperparameters (config `base`)
├── scripts/                     # ← every runnable entry point lives here
│   ├── preprocess_pretrain_dataset.py
│   ├── train_kpgt.py
│   ├── preprocess_downstream_dataset.py
│   ├── finetune.py
│   ├── run_hpo.py
│   ├── umap_split.py
│   ├── evaluation.py
│   ├── extract_features.py
│   └── plot_training_loss.py
├── datasets/                    # ← you create this (see "Download data")
├── models/                      # ← you create this (see "Download data")
└── environment.yml
```

> **Important:** all scripts use relative paths (`sys.path.append("..")`, `../datasets/`, `../models/`).
> Always `cd scripts` before running anything.

## 1. Setup environment

```bash
git clone https://github.com/Nhhuyd20/KITE.git
cd KITE

conda env create -f environment.yml
conda activate KPGT
```

Core dependencies pinned by `environment.yml`:

| Package | Version | Notes |
|---|---|---|
| Python | 3.7.13 | |
| PyTorch | 1.10.0 | built against CUDA 11.3 / cuDNN 8.2 |
| CUDA toolkit | 11.3.1 | |
| **DGL** | **0.7.2** | conda package `dgl-cuda11.3` (channel `dglteam`) |
| **DGL-LifeSci** | **0.2.9** | installed via pip |
| RDKit | 2021.09.2 | |
| NumPy / pandas / SciPy | 1.21.5 / 1.3.5 / 1.7.3 | |
| scikit-learn | 1.0.2 | |
| TensorBoard | 2.6.0 | |

If your GPU driver does not support CUDA 11.3, replace `dgl-cuda11.3=0.7.2` and the `pytorch` line in `environment.yml` with the matching CUDA build — but keep DGL at **0.7.x**, because `src/data/collator.py` and `src/data/featurizer.py` rely on the DGL 0.7 graph API and break on DGL ≥ 1.0.

Check the installed versions and that the GPU is visible:

```bash
python -c "import torch, dgl, dgllife, rdkit; \
print('torch', torch.__version__, '| cuda', torch.cuda.is_available()); \
print('dgl', dgl.__version__, '| dgllife', dgllife.__version__, '| rdkit', rdkit.__version__)"
```

Expected output:

```
torch 1.10.0 | cuda True
dgl 0.7.2 | dgllife 0.2.9 | rdkit 2021.09.2
```

## 2. Download data and pre-trained model

Datasets, splits and the pre-trained KITE checkpoint are hosted on Google Drive:

**https://drive.google.com/drive/folders/1fKLCC5Lvg2vKEl_o1sF9cVRP3uFytQOI?usp=drive_link**

Unzip the archives into the repository root so that the layout looks like this:

```
KITE/
├── datasets/
│   ├── chembl29/                       # pre-training corpus
│   │   ├── sampled_smiles_3.smi        # 965,812 SMILES, one per line
│   │   ├── rdkfp1-7_512.npz            # produced by preprocessing
│   │   └── molecular_descriptors.npz   # produced by preprocessing
│   └── bace/                           # one folder per downstream dataset
│       ├── bace.csv                    # columns: smiles, <task_1>, ...
│       ├── splits/
│       │   ├── scaffold-0.npy          # [train_idx, val_idx, test_idx]
│       │   ├── scaffold-1.npy
│       │   └── scaffold-2.npy
│       ├── bace_5.pkl                  # DGL graphs (produced by preprocessing)
│       ├── rdkfp1-7_512.npz
│       └── molecular_descriptors.npz
└── models/
    ├── pretrained/base/base.pth        # pre-trained KITE backbone
    └── downstream/<dataset>/*.pth      # fine-tuned checkpoints
```

## 3. Pre-training

Skip this section if you use the released `base.pth`.

### Step 1 — Extract fingerprints and descriptors

```bash
cd scripts
python preprocess_pretrain_dataset.py --data_path ../datasets/chembl29/ --n_jobs 32
```

Produces `rdkfp1-7_512.npz` (512-bit RDKit fingerprints) and `molecular_descriptors.npz` (200 normalized RDKit-2D descriptors). Budget several hours for the full corpus.



### Step 2 — Run pre-training

python train_kpgt.py \
    --config base \
    --data_path ../datasets/chembl29/ \
    --save_path ../models/pretrained/base/ \
    --n_steps 100000 \
    --n_threads 8 \
    --n_devices 1 \
    --seed 22


Model hyperparameters (768-d embeddings, 12 layers, 12 heads, path length 5, masking rate 0.5) are defined in `src/model_config.py` under the key `base`.


## 4. Fine-tuning

### Step 1 — Preprocess the downstream dataset

Builds the molecular line graphs and extracts fingerprints and descriptors:

```bash
cd scripts
python preprocess_downstream_dataset.py --data_path ../datasets64/ --dataset bace --n_jobs 8
```

### Step 2 — Fine-tune

**Classification**

```bash
python finetune.py \
    --config base \
    --model_path ../models/pretrained/base/base.pth \
    --data_path ../datasets64/ \
    --dataset bace \
    --dataset_type classification \
    --metric rocauc \
    --split scaffold-0 \
    --n_epochs 50 --batch_size 32 \
    --lr 3e-5 --dropout 0 --weight_decay 0
```

**Regression**

```bash
python finetune.py \
    --config base \
    --model_path ../models/pretrained/base/base.pth \
    --data_path ../datasets64/ \
    --dataset freesolv \
    --dataset_type regression \
    --metric rmse \
    --split scaffold-0 \
    --n_epochs 50 --batch_size 32 \
    --lr 3e-5 --dropout 0 --weight_decay 0
```

### Benchmark datasets

| `--dataset` | `--dataset_type` | `--metric` | Molecules | Tasks |
|---|---|---|---|---|
| `bace`     | classification | `rocauc` | 1,513 | 1 |
| `bbbp`     | classification | `rocauc` | 2,039 | 1 |
| `clintox`  | classification | `rocauc` | 1,478 | 2 |
| `sider`    | classification | `rocauc` | 1,427 | 27 |
| `tox21`    | classification | `rocauc` | 7,831 | 12 |
| `toxcast`  | classification | `rocauc` | 8,575 | 617 |
| `estrogen` | classification | `rocauc` | 3,122 | 1 |
| `metstab`  | classification | `rocauc` | 2,267 | 1 |
| `esol`     | regression | `rmse` | 1,128 | 1 |
| `lipo`     | regression | `rmse` | 4,200 | 1 |
| `freesolv` | regression | `rmse` | 642 | 1 |

Supported metrics: `rocauc`, `ap`, `mcc`, `acc` (classification) and `rmse`, `mae`, `r2`, `spearman`, `pearson` (regression). To reproduce the MCC / Average-Precision tables in the paper, rerun the same command with `--metric mcc` or `--metric ap`.

### Recommended hyperparameter grid

| Hyperparameter | Search range |
|---|---|
| Learning rate (`--lr`) | 1e-6, 3e-6, 1e-5, 3e-5, 5e-5 |
| Dropout (`--dropout`) | 0, 0.05, 0.1, 0.2 |
| Weight decay (`--weight_decay`) | 0, 1e-6, 1e-4 |
| Batch size (`--batch_size`) | 32,64 |
| Predictor layers (`--n_predictor_layers`) | 1,2,3 |
| Predictor hidden size (`--d_predictor_hidden`) | 124, 256, 512 |

### Optional fine-tuning strategies

| Flag | Strategy | Main sub-arguments |
|---|---|---|
| `--use_flag`   | FLAG adversarial augmentation | `--flag_m`, `--flag_step_size` |
| `--use_llrd`   | Layer-wise LR decay | `--llrd_decay_coef` |
| `--use_l2sp`   | L2-SP regularization toward the pre-trained weights | `--l2sp_weight` |
| `--use_reinit` | Re-initialize the top-N Transformer layers | `--reinit_n_layers` |

## 5. Extract latent features

Export the pre-trained molecular embeddings for any dataset — useful for clustering, t-SNE/UMAP visualisation, or as descriptors for a classical ML model.

```bash
cd scripts

# Step 1 — preprocess (skip if already done)
python preprocess_downstream_dataset.py --data_path ../datasets64/ --dataset bace --n_jobs 8

# Step 2 — extract
python extract_features.py \
    --config base \
    --name kite_base \
    --model_path ../models/pretrained/base/base.pth \
    --data_path ../datasets64/ \
    --dataset bace
```

The result is saved to `../datasets/bace/kpgt_kite_base.npz` under the key `fps`:

```python
import numpy as np
fps = np.load("../datasets/bace/kpgt_kite_base.npz")["fps"]
print(fps.shape)   # (n_molecules, 2304)
```

The 2304-d vector concatenates the fingerprint virtual-node embedding, the descriptor virtual-node embedding, and the mean-pooled triplet-node embedding (3 × 768).


## Citation

If you use KITE in your research, please cite:

```bibtex
@article{nguyen2025kite,
  title   = {KITE: A Knowledge-Infused Transformer Encoder for Molecular Property Prediction},
  author  = {Nguyen, Hoang-Huy and To, Van-Thinh and Truong, Tuyen Ngoc and Phan, Tieu-Long},
  journal = {ChemRxiv},
  year    = {2025},
  doi     = {10.26434/chemrxiv.15006882},
  url     = {https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15006882/v1}
}
```

KITE builds on KPGT, which should be cited as well:

```bibtex
@article{li2023knowledge,
  title     = {A knowledge-guided pre-training framework for improving molecular representation learning},
  author    = {Li, Han and Zhang, Ruotian and Min, Yaosen and Ma, Dacheng and Zhao, Dan and Zeng, Jianyang},
  journal   = {Nature Communications},
  volume    = {14},
  number    = {1},
  pages     = {7568},
  year      = {2023},
  publisher = {Nature Publishing Group UK London}
}
```

## Authors

- [Hoang-Huy Nguyen](https://github.com/Nhhuyd20)
- Van-Thinh To
- Tuyen Ngoc Truong
- [Tieu-Long Phan](https://tieulongphan.github.io/)

## Acknowledgments

This work was supported by the European Union's Horizon Europe research and innovation programme under Marie Skłodowska-Curie grant agreement No. 101072930 (TACsy — Training Alliance for Computational Systems Chemistry). Additional partial funding was provided by the Korea International Cooperation Agency (KOICA) under the project "Education and Research Capacity Building Project at University of Medicine and Pharmacy at Ho Chi Minh City", conducted from 2025 to 2026 (Project No. 2021-00020-3).

Views and opinions expressed are those of the authors only and do not necessarily reflect those of the European Union. Neither the European Union nor the granting authority can be held responsible for them.

We also thank the authors of [KPGT](https://github.com/lihan97/KPGT) and [KGG](https://github.com/Medicine-Artificial-Intelligence/KGGraph), whose work this framework builds upon.

## License

KITE is licensed under the Apache License, Version 2.0 — see the [LICENSE](LICENSE) file for details.