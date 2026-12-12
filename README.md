# KITE

**Knowledge-Infused Transformer Encoder for molecular property prediction**

KITE is a graph Transformer for molecular property prediction. It builds on the KPGT bond-centered backbone (BEAM, also called LiGhT) and changes the atom features. Atoms are described by their periodic-table period and group, and hybridization is a five-component vector derived from VSEPR theory.

KITE was pre-trained on 965,812 molecules from ChEMBL29 and fine-tuned on eleven datasets, nine from MoleculeNet plus Estrogen and MetStab.

<p align="center">
  <img src="docs/KITE-Model.png" alt="Overview of the KITE model" width="850">
</p>

## Features

- Atom features based on period, group and a VSEPR hybridization vector.
- Triplet tokens `(atom, bond, atom)` on the molecular line graph.
- Knowledge-guided pre-training with three objectives: masked triplets, RDKit fingerprints (512 bits) and 200 molecular descriptors.
- Pre-training set sampled with at most three molecules per Bemis-Murcko scaffold.
- Scaffold and UMAP splits for eight classification and three regression datasets.
- ROC-AUC, RMSE, MCC and Average Precision.
- Export of 2304-dimensional molecular embeddings.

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
├── docs/                        # model figure
├── datasets/                    # pretraining data (see "Download data")
├── datasets64/                  # downstream datasets and splits
├── models/                      # ← you create this (see "Download data")
└── environment.yml
```

Run each command from the directory stated in its section.

## 1. Set up the environment

### Docker on a Linux NVIDIA host

Build the Linux x86-64 image from the repository root. The host needs a compatible
NVIDIA driver and a Docker installation configured with the NVIDIA Container
Toolkit.

```bash
docker build --platform linux/amd64 -t kite .
docker run --rm --gpus all kite python -c 'import dgl, torch; assert torch.cuda.is_available(); assert dgl.graph(([0], [1])).to("cuda").num_edges() == 1; print(torch.__version__, torch.version.cuda, dgl.__version__, torch.cuda.get_device_name(0))'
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
  --workdir /opt/kite/scripts kite bash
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
The [KITE source code](https://doi.org/10.5281/zenodo.25107915) is archived separately.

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

For the UMAP results, copy the three files from `splits/umap/<dataset>/` in the Zenodo data ZIP to `datasets64/<dataset>/splits/`. There are 33 partitions, covering all eleven datasets. The original KITE benchmark has one score per split, and its training seeds are not recorded. In the later UMAP comparison, KITE and each of the four baselines use seeds 22, 23 and 24 on every split.

In the repeated ablation runs, `w/o Bond` keeps the five bond-type indicators. `w/o HyBo` uses the same bond inputs and also removes the atom hybridization vector. Both keep the masked-triplet loss. The input layout of the original seed-42 ablation runs is not recorded. Their checkpoints are `base_wobond.pth` and `base_wohybo.pth` (runner names `base_bobond.pth` and `base_bohybo.pth`).

## 3. Pre-training

From `scripts/`, generate the descriptors and fingerprints, then pre-train. Pre-training uses AdamW with learning rate `2e-4`, weight decay `1e-6`, batch size 64 and 100,000 steps (paper, Table S5).

```bash
mkdir -p ../models/pretrained/reproduced
python preprocess_pretrain_dataset.py --data_path ../datasets/chembl29/ --n_jobs 8
python train_kpgt.py --config base --data_path ../datasets/chembl29/ \
    --save_path ../models/pretrained/reproduced/ --n_steps 100000 \
    --n_threads 8 --n_devices 1 --seed 22
```

## 4. Fine-tune and evaluate

Run from `scripts/` or from the container shell. Preprocessing writes the graph cache, the fingerprints and the descriptors into each dataset directory.

```bash
python preprocess_downstream_dataset.py --data_path ../datasets64 --dataset bace --n_jobs 4
python preprocess_downstream_dataset.py --data_path ../datasets64 --dataset freesolv --n_jobs 4
mkdir -p ../models/downstream
```

To check an installation, train one epoch with checkpoint selection on the validation set, then evaluate the saved checkpoint.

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

These one-epoch runs only check that the commands work. To reproduce reported scores, use the epoch limit and hyperparameters of the experiment.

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

Supported metrics are `rocauc`, `ap`, `mcc` and `acc` for classification, and `rmse`, `mae`, `r2`, `spearman` and `pearson` for regression. Run `evaluation.py` with `--metric mcc` or `--metric ap` on the same checkpoint to get these metrics.

### Scaffold model selection

The original KITE scaffold benchmark used one run per dataset and split, batch size 32, up to 100 epochs and early stopping with patience 20. The [trainer used then](https://github.com/Nhhuyd20/KITE/blob/da9b579bdfddff1175cc92eaabdbcbe6acb4200d/src/trainer/finetune_trainer.py#L57-L84) evaluated the test set at every epoch and reported the test score of the epoch chosen on validation. How hyperparameter trials were chosen, including whether those test scores were used, is not documented.

The learning rate, dropout and weight decay of all 33 original runs are in Table S7 of the paper, rounded to one significant figure.

For KPGT-sub (KPGT pre-trained on the KITE molecules), settings were chosen on validation from learning rates {1e-6, 3e-6, 1e-5, 3e-5, 5e-5}, dropout {0, 0.05, 0.1, 0.2} and weight decay {0, 1e-6, 1e-4}, with batch size 32 and seeds 0, 1 and 2 on each of the three scaffold splits. Score files and checkpoints use the earlier name `KPGT-matched`. The checkpoint is `checkpoints/kpgt_matched.pth`.

### Optional fine-tuning strategies

| Flag | Strategy | Main sub-arguments |
|---|---|---|
| `--use_flag`   | FLAG adversarial augmentation | `--flag_m`, `--flag_step_size` |
| `--use_llrd`   | Layer-wise LR decay | `--llrd_decay_coef` |
| `--use_l2sp`   | L2-SP regularization toward the pre-trained weights | `--l2sp_weight` |
| `--use_reinit` | Re-initialize the top-N Transformer layers | `--reinit_n_layers` |

## 5. Hyperparameter search, splits and loss curves

Run the scripts from `scripts/`. By default, `run_hpo.py` tries six settings per split: learning rates {1e-5, 3e-5, 5e-5} with dropout {0, 0.1}. Use `--grid` to pass a different grid. List the settings first with a dry run.

```bash
python run_hpo.py --model_path ../models/pretrained/base/base_64_1e6.pth \
    --data_path ../datasets64 --dataset bace --dataset_type classification \
    --metric rocauc --splits scaffold-0 scaffold-1 scaffold-2 --dry_run
```

Remove `--dry_run` to run the search. The script selects on the validation score and evaluates each test split once. The log of the original search is not included.

The software versions used for the original UMAP splits are not recorded, so use the archived indices to reproduce the reported results. To create a new partition, give it a new name.

```bash
python umap_split.py --data_path ../datasets64 --dataset bace \
    --split_name umap-example --seed 0
```

Plot training and validation losses from an exported CSV.

```bash
python plot_training_loss.py --loss_csv ../results/bace-smoke/loss_history.csv \
    --output ../results/bace-smoke/loss.png
```

### Benchmark score files

## 6. Extract latent features

Export pre-trained molecular embeddings for clustering, visualisation or use as descriptors in another model.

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
@article{nguyen2026kite,
  title   = {KITE: Knowledge-Infused Transformer Encoder for Molecular Property Prediction},
  author  = {Nguyen, Hoang-Huy and To, Van-Thinh and Truong, Tuyen Ngoc and Phan, Tieu-Long},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15006882/v1},
  url     = {https://doi.org/10.26434/chemrxiv.15006882/v1}
}
```

Please also cite KPGT:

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
