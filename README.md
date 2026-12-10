# KITE


---

**KITE — Knowledge-Infused Transformer Encoder for molecular property prediction**

Predicting molecular properties with AI is a transformative approach, but the effectiveness of such models depends heavily on the quality of the molecular representation. Graph Neural Networks (GNNs) combined with Self-Supervised Learning (SSL) have achieved considerable success, yet they remain limited in their ability to capture long-range interactions and to integrate fundamental chemical information such as atomic period, group, and orbital hybridization.

KITE addresses these limitations by leveraging the Transformer architecture, which is well suited to processing long-range dependencies, and integrating fundamental chemical information directly into its input features. The model is built around the **Bond-Edge Attention Model (BEAM)** architecture to represent information carried by chemical bonds. The principal design change lies in the atomic features: one-hot encoding is replaced by atom identification based on **periodic-table period and group**, while the hybridization state is represented by a **five-component vector derived from Valence Shell Electron Pair Repulsion (VSEPR) theory**.

KITE was pre-trained with a **Knowledge-Guided Pre-training Strategy (KPS)** on 965,812 molecules from ChEMBL29, then fine-tuned on eleven benchmark datasets — nine drawn from MoleculeNet together with Estrogen and MetStab. Performance was evaluated with ROC-AUC and RMSE, alongside a data-contamination analysis based on canonical SMILES.

| | KITE (original benchmark) | KPGT (published benchmark) |
|---|---|---|
| 8 classification datasets — avg. ROC-AUC ↑ | **0.854** | 0.843 |
| 3 regression datasets — avg. RMSE ↓ | **1.020** | 1.175 |
| Exact-molecule overlap (original audit, Table S7) ↓ | **24.9%** | 86.9% |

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
│   ├── Data/feature/            # period and group lookup
│   └── KGGChem/                 # atom features and hybridization (VSEPR)
├── src/
│   ├── data/                    # featurizer, collators, datasets, descriptors
│   │   └── period_group_config.py
│   ├── model/light.py           # BEAM / LiGhT graph transformer
│   ├── trainer/                 # pre-train & fine-tune trainers, evaluator, scheduler
│   └── model_config.py          # model hyperparameters (config `base`)
├── scripts/                     # Model training, evaluation, and utilities
│   ├── preprocess_pretrain_dataset.py
│   ├── train_kpgt.py
│   ├── preprocess_downstream_dataset.py
│   ├── finetune.py
│   ├── run_hpo.py
│   ├── umap_split.py
│   ├── evaluation.py
│   ├── extract_features.py
│   └── plot_training_loss.py
├── datasets/                    # pretraining data (see "Download data")
├── datasets64/                  # downstream datasets and splits
├── models/                      # ← you create this (see "Download data")
└── environment.yml
```

Run the commands below from the stated directory. The examples use `scripts/` as the
working directory for the original training and evaluation entry points.

## 1. Set up the environment

### Docker on a Linux NVIDIA host

Build the Linux x86-64 image from the repository root. The host needs a compatible
NVIDIA driver and a Docker installation configured with the NVIDIA Container
Toolkit.

```bash
docker build --platform linux/amd64 -t kite:revision-dd .
docker run --rm --gpus all kite:revision-dd python -c 'import dgl, torch; assert torch.cuda.is_available(); assert dgl.graph(([0], [1])).to("cuda").num_edges() == 1; print(torch.__version__, torch.version.cuda, dgl.__version__, torch.cuda.get_device_name(0))'
```

After preparing the input directories below, open a container shell from the
repository root. The mounted folders let the container write caches, checkpoints,
and logs as the host user.

```bash
mkdir -p datasets results/tensorboard
docker run --rm -it --gpus all --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --mount "type=bind,src=$(pwd)/datasets,dst=/opt/kite/datasets" \
  --mount "type=bind,src=$(pwd)/datasets64,dst=/opt/kite/datasets64" \
  --mount "type=bind,src=$(pwd)/models,dst=/opt/kite/models" \
  --mount "type=bind,src=$(pwd)/results,dst=/opt/kite/results" \
  --mount "type=bind,src=$(pwd)/results/tensorboard,dst=/opt/kite/scripts/tensorboard" \
  --workdir /opt/kite/scripts kite:revision-dd bash
```

### Conda on a Linux NVIDIA host

From the repository root:

```bash
conda env create -f environment-linux-gpu.yml
conda activate kite
```

[`environment-linux-gpu.yml`](environment-linux-gpu.yml) pins Python 3.7,
PyTorch 1.10, CUDA 11.3, DGL 0.7.2 and the scientific dependencies. Use a host
GPU compatible with this stack.

## 2. Download data and pretrained weights

Download `KITE_pretrained_weights_and_data.zip` from the [KITE data and checkpoints archive on Zenodo](https://doi.org/10.5281/zenodo.24629477). It contains 13 pre-trained checkpoints, 965,812 sampled ChEMBL29 SMILES, all 33 UMAP partitions, a README and SHA-256 checksums.
The [KITE v1.1 source code](https://doi.org/10.5281/zenodo.24632109) is archived separately.

The [KPGT data release](https://doi.org/10.6084/m9.figshare.19914811) contains the benchmark CSVs and scaffold splits in `datasets/<dataset>/`. Copy each dataset directory to `datasets64/`. The split indices refer to the original CSV row order.
The [original KITE Google Drive folder](https://drive.google.com/drive/folders/1fKLCC5Lvg2vKEl_o1sF9cVRP3uFytQOI?usp=drive_link) is a mirror.

From the Zenodo data ZIP, place `corpus/sampled_smiles_3.smi` in `datasets/chembl29/`. Extract `checkpoints/base_64_1e6.pth` and place it
at `models/pretrained/base/base_64_1e6.pth`. Verify its SHA-256 checksum:

```text
121f798208d01c8448eb0f170351666d029a08fd881ddfd8cc4b49dbaff1fcc5
```

Arrange the inputs relative to the repository root:

```text
KITE/
├── datasets/
│   └── chembl29/
│       └── sampled_smiles_3.smi
├── datasets64/
│   └── bace/
│       ├── bace.csv
│       └── splits/
│           ├── scaffold-0.npy
│           ├── scaffold-1.npy
│           └── scaffold-2.npy
└── models/
    └── pretrained/base/base_64_1e6.pth
```

For the reported UMAP results, copy the three files from `splits/umap/<dataset>/` in the Zenodo data ZIP to `datasets64/<dataset>/splits/`. These 33 archived partitions cover all eleven datasets. The historical KITE benchmark recorded one score per split and its training seeds are unverified. The revision's fixed-setting KITE runs and each of the four baselines use three seeds per split (22, 23 and 24).

In the verified ablation replicates, `w/o Bond` retained the five bond-type indicators. `w/o HyBo` used the same bond inputs and also removed the five-component atom VSEPR hybridization vector. Both variants retained the masked-triplet prediction loss. The archived README describes the released checkpoints, and the historical seed-42 input layout remains unverified. The [release notes](docs/release.md#bond-ablation-checkpoints) give the checkpoint filenames and feature layouts.

## 3. Pretraining

From `scripts/`, generate descriptors and fingerprints from the 965,812-SMILES
corpus. The original run used AdamW, learning rate `2e-4`, weight decay `1e-6`, batch size 64 and 100,000 updates (Supporting Table S4). In v1.1, `scripts/train_kpgt.py` constructs `torch.optim.Adam` and `src/model_config.py` sets `base` weight decay to `1e-8`. To use the reported settings, change the optimizer import and constructor to `AdamW` and set `weight_decay` to `1e-6` before running the example.

```bash
mkdir -p ../models/pretrained/reproduced
python preprocess_pretrain_dataset.py --data_path ../datasets/chembl29/ --n_jobs 8
python train_kpgt.py --config base --data_path ../datasets/chembl29/ \
    --save_path ../models/pretrained/reproduced/ --n_steps 100000 \
    --n_threads 8 --n_devices 1 --seed 22
```

## 4. Fine-tune and evaluate

Run from `scripts/` or from the container shell opened above. Preprocessing
writes the DGL graph cache, 512-bit fingerprint matrix, and 200 molecular
descriptors under each dataset directory.

```bash
python preprocess_downstream_dataset.py --data_path ../datasets64 --dataset bace --n_jobs 4
python preprocess_downstream_dataset.py --data_path ../datasets64 --dataset freesolv --n_jobs 4
mkdir -p ../models/downstream
```

For a clean-install check, train each example for one epoch with validation-only checkpoint selection, then evaluate its saved checkpoint.

```bash
python finetune.py --config base --model_path ../models/pretrained/base/base_64_1e6.pth \
    --data_path ../datasets64 --dataset bace --dataset_type classification \
    --metric rocauc --split scaffold-0 --seed 22 --n_epochs 1 --n_threads 1 \
    --lr 3e-5 --dropout 0 --weight_decay 0 --validation_only --checkpoint_out ../models/downstream/bace-smoke.pth \
    --output_dir ../results/bace-smoke
python evaluation.py --config base --model_path ../models/downstream/bace-smoke.pth \
    --data_path ../datasets64 --dataset bace --dataset_type classification \
    --metric rocauc --split scaffold-0

python finetune.py --config base --model_path ../models/pretrained/base/base_64_1e6.pth \
    --data_path ../datasets64 --dataset freesolv --dataset_type regression \
    --metric rmse --split scaffold-0 --seed 22 --n_epochs 1 --n_threads 1 \
    --lr 3e-5 --dropout 0 --weight_decay 0 --validation_only --checkpoint_out ../models/downstream/freesolv-smoke.pth
python evaluation.py --config base --model_path ../models/downstream/freesolv-smoke.pth \
    --data_path ../datasets64 --dataset freesolv --dataset_type regression \
    --metric rmse --split scaffold-0
```

The one-epoch runs check installation and file compatibility. Use the experiment's
recorded epoch cap and hyperparameters when reproducing reported scores.

### Benchmark datasets

| `--dataset` | `--dataset_type` | `--metric` | Molecules | Tasks |
|---|---|---|---|---|
| `bace`     | classification | `rocauc` | 1,513 | 1 |
| `bbbp`     | classification | `rocauc` | 2,039 | 1 |
| `clintox`  | classification | `rocauc` | 1,478 | 2 |
| `sider`    | classification | `rocauc` | 1,427 | 27 |
| `tox21`    | classification | `rocauc` | 7,831 | 12 |
| `toxcast`  | classification | `rocauc` | 8,575 | 617 |
| `estrogen` | classification | `rocauc` | 3,122 | 2 |
| `metstab`  | classification | `rocauc` | 2,267 | 2 |
| `esol`     | regression | `rmse` | 1,128 | 1 |
| `lipo`     | regression | `rmse` | 4,200 | 1 |
| `freesolv` | regression | `rmse` | 642 | 1 |

The two Estrogen label columns are `alpha` and `beta`. The two MetStab columns are `high` and `low`.

Supported metrics: `rocauc`, `ap`, `mcc`, `acc` (classification) and `rmse`, `mae`, `r2`, `spearman`, `pearson` (regression). Evaluate the same selected checkpoint with `evaluation.py --metric mcc` or `--metric ap` to obtain additional classification metrics.

### Scaffold model selection

The original KITE scaffold benchmark used one run per dataset and split, a batch size of 32 and up to 100 epochs, with early stopping after 20 epochs without validation improvement. The pre-revision trainer evaluated the test set every epoch and reported the test score at the epoch chosen by validation. The rule for choosing among hyperparameter trials, including any use of those visible test scores, remains undocumented. [Pre-revision trainer](https://github.com/Nhhuyd20/KITE/blob/da9b579bdfddff1175cc92eaabdbcbe6acb4200d/src/trainer/finetune_trainer.py#L57-L84)

The [Table S17 settings](docs/release.md#original-kite-scaffold-settings) give the learning rate, dropout and weight decay for all 33 original KITE runs rounded to one significant figure. For the KPGT-matched comparison, settings were selected by validation from learning rates {1e-6, 3e-6, 1e-5, 3e-5, 5e-5}, dropout rates {0, 0.05, 0.1, 0.2} and weight decays {0, 1e-6, 1e-4}. This comparison used batch size 32 and seeds 0, 1 and 2 on each of the three scaffold splits.

### Optional fine-tuning strategies

| Flag | Strategy | Main sub-arguments |
|---|---|---|
| `--use_flag`   | FLAG adversarial augmentation | `--flag_m`, `--flag_step_size` |
| `--use_llrd`   | Layer-wise LR decay | `--llrd_decay_coef` |
| `--use_l2sp`   | L2-SP regularization toward the pre-trained weights | `--l2sp_weight` |
| `--use_reinit` | Re-initialize the top-N Transformer layers | `--reinit_n_layers` |

## 5. Reproduce model selection, splits, and loss curves

Run the scripts from `scripts/`. The v1.1 HPO script defaults to six candidates per split, combining learning rates {1e-5, 3e-5, 5e-5} with dropout rates {0, 0.1}. Preview them with the following command.

```bash
python run_hpo.py --model_path ../models/pretrained/base/base_64_1e6.pth \
    --data_path ../datasets64 --dataset bace --dataset_type classification \
    --metric rocauc --splits scaffold-0 scaffold-1 scaffold-2 --dry_run
```

Omit `--dry_run` to run the search. `run_hpo.py` fits candidates with `--validation_only`, selects by validation score and evaluates the selected checkpoint once per test split. Its default selects settings per split. This workflow is available in v1.1. The deposited files contain no completed original HPO trial log.

The original UMAP software versions are unverified. Use the archived indices for the reported results. To generate a new example partition, give it a separate name.

```bash
python umap_split.py --data_path ../datasets64 --dataset bace \
    --split_name umap-example --seed 0
```

Plot an exported training and validation loss CSV with:

```bash
python plot_training_loss.py --loss_csv ../results/bace-smoke/loss_history.csv \
    --output ../results/bace-smoke/loss.png
```

### Benchmark score files

The [v1.1 workbook](https://github.com/Nhhuyd20/KITE/blob/v1.1/Result.xlsx) has the historical KITE UMAP values in `ablation!A103:H105` and `A109:C111`. The three FreeSolv entries (2.330, 1.122 and 0.619 kcal/mol) average 1.357 kcal/mol in [this checkout](Result.xlsx). The retained HPO row labels 0.619 as validation RMSE and reports 0.716 as test RMSE. The original split-2 run is unverified, so the revision omits historical FreeSolv from its UMAP test comparison.

On scaffold-0, the code workbook (`b99d618`) gives unitless ROC-AUCs of 0.889 for BACE and 0.920 for MetStab. Both the July paper workbook (`9a3d190`) and the article CSV (`c8b5e68`) give 0.896 and 0.863. On ESOL scaffold-2, both workbooks give RMSE 0.669 and the article CSV gives 0.668, in log₁₀ solubility units (molar concentration). The [workbook erratum](docs/release.md#historical-workbook-scores) identifies the source cells and the conflicting BACE and MetStab summaries. The original run records are still needed to reconcile them.

## 6. Extract latent features

Export the pre-trained molecular embeddings for any dataset — useful for clustering, t-SNE/UMAP visualisation, or as descriptors for a classical ML model.

```bash
cd scripts

# Step 1 — preprocess (skip if already done)
python preprocess_downstream_dataset.py --data_path ../datasets64/ --dataset bace --n_jobs 8

# Step 2 — extract
python extract_features.py \
    --config base \
    --name kite_base \
    --model_path ../models/pretrained/base/base_64_1e6.pth \
    --data_path ../datasets64/ \
    --dataset bace
```

The result is saved to `../datasets64/bace/kpgt_kite_base.npz` under the key `fps`:

```python
import numpy as np
fps = np.load("../datasets64/bace/kpgt_kite_base.npz")["fps"]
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

We also thank the authors of [KPGT](https://github.com/lihan97/KPGT) and [KGG](https://github.com/VanThinhTo/KGGraph), whose work this framework builds upon.

## License

The source code is licensed under [Apache License 2.0](LICENSE). EMBL-EBI distributes the ChEMBL29 corpus under [CC BY-SA 3.0](https://www.ebi.ac.uk/chembl/).
