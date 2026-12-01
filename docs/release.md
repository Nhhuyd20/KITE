# KITE release notes

## Published records

The two Zenodo records were published on 28 November 2026.

| Record | Download and contents |
| --- | --- |
| [Data and weights, 10.5281/zenodo.24629477](https://doi.org/10.5281/zenodo.24629477) | `KITE_zenodo_data_draft.zip` contains 13 pre-training checkpoints, the 965,812-SMILES corpus, 33 UMAP partitions, revision results and `SHA256SUMS`. |
| [Software v1.1, 10.5281/zenodo.24632109](https://doi.org/10.5281/zenodo.24632109) | `KITE-v1.1-source.zip` contains the source tree at commit `79d96690b5576c09ef43d6c8d5326b46dcab0043`, including the scripts, Dockerfile, environment files and original `Result.xlsx`. |

In the data ZIP, `corpus/sampled_smiles_3.smi` belongs under `datasets/chembl29/` in the code checkout, `checkpoints/base_64_1e6.pth` under `models/pretrained/base/`, and `splits/umap/<dataset>/umap-{0,1,2}.npy` under `datasets64/<dataset>/splits/`. The UMAP arrays index train, validation and test rows in the upstream CSV order. The eleven benchmark CSVs and their scaffold splits are in `datasets/<dataset>/` inside the KPGT download. [KPGT datasets](https://doi.org/10.6084/m9.figshare.19914811)

| Data ZIP directory | Results available |
| --- | --- |
| `results/r1_4/` | Overlap and nearest-neighbour Tanimoto summaries by dataset and scaffold for both pre-training corpora, with audit metadata. |
| `results/r3_4/` | Matched and unmatched test-subset metrics, counts and audit metadata. The metadata identifies 33 prediction files used in the audit. The deposited results are the aggregate CSVs. |
| `results/r3_5/` | `r3_5_runs.csv` contains the 66 fixed-setting seed-22 scaffold runs for KITE and the descriptor-only MLP. `r3_5_ablation_table.csv` contains their dataset summaries. |

Run `shasum -a 256 -c SHA256SUMS` from the extracted data ZIP. Its manifest gives `121f798208d01c8448eb0f170351666d029a08fd881ddfd8cc4b49dbaff1fcc5` for the released main checkpoint.

## Recommended correction to the data README

As checked on 1 December 2026, the public record has no description giving a correction. The README inside the published ZIP says that `w/o Bond` retained five bond-type indicators and defines `w/o HyBo` by reference to that variant. The authors confirmed that both experiments disabled all bond inputs. Both ablation checkpoints have a five-column bond-input projection and the same 21,482-class masked-triplet prediction head as full KITE. The projection width records the tensor shape. The authors' confirmation establishes which inputs were active.

For a future data release, replace lines 16–17 of the extracted `README.md` with the following two rows.

```markdown
| `checkpoints/base_wobond.pth` | KITE w/o Bond disables all bond input features, including the five bond-type indicators. It retains the masked-triplet prediction loss. The experiment runner uses the filename `base_bobond.pth`. |
| `checkpoints/base_wohybo.pth` | KITE w/o HyBo disables all bond input features and removes the five-component atom VSEPR hybridization vector. It retains the masked-triplet prediction loss. The experiment runner uses the filename `base_bohybo.pth`. |
```

The published README has SHA-256 `ba72cace459db211a5ed9de3c330e42dcacf515319e51cb07c0be28345cbccf1`. Applying just these two replacements gives `27544b1b8256621e8af688a472d5faa9e5c9d1b31f3bf2eefaeb1b2ddfecb3d6`. In a new staging copy, use that digest for the `README.md` entry in `SHA256SUMS` and run the verification command above.

## Original KITE scaffold settings

Supporting Table S17 of the revised manuscript reports the selected learning rate, dropout rate and weight decay for each dataset and split, rounded to one significant figure. Each cell below gives `--lr`, `--dropout` and `--weight_decay` in that order. Batch size was 32, with a two-layer predictor of hidden width 256.

| Dataset | scaffold-0 | scaffold-1 | scaffold-2 |
| --- | --- | --- | --- |
| BACE | 2e-4, 0.4, 4e-6 | 5e-5, 0, 4e-4 | 5e-4, 0.2, 4e-3 |
| BBBP | 2e-4, 0.4, 9e-4 | 3e-4, 0, 2e-4 | 5e-4, 0, 4e-3 |
| ClinTox | 2e-4, 0.4, 4e-6 | 3e-4, 0, 4e-6 | 4e-4, 0.2, 4e-3 |
| SIDER | 4e-4, 0.1, 2e-6 | 3e-4, 0.1, 4e-6 | 5e-4, 0.2, 2e-5 |
| Estrogen | 8e-4, 0.5, 8e-6 | 3e-4, 0.5, 2e-3 | 4e-4, 0, 6e-3 |
| MetStab | 4e-4, 0.4, 2e-6 | 3e-4, 0.2, 2e-6 | 4e-4, 0.2, 6e-3 |
| Tox21 | 1e-4, 0, 2e-5 | 5e-5, 0.4, 4e-4 | 6e-4, 0.5, 2e-5 |
| ToxCast | 4e-4, 0.4, 2e-3 | 4e-4, 0.2, 7e-4 | 4e-4, 0.4, 3e-5 |
| FreeSolv | 6e-4, 0.4, 3e-3 | 9e-4, 0.1, 2e-4 | 2e-5, 0.1, 2e-5 |
| ESOL | 8e-4, 0.3, 2e-4 | 9e-4, 0.4, 9e-5 | 9e-4, 0.3, 2e-5 |
| Lipo | 7e-4, 0, 9e-6 | 7e-4, 0.1, 3e-5 | 7e-4, 0.2, 2e-3 |

The pre-revision trainer chose the epoch by validation and evaluated test scores during training. The original trial-selection rule and full-precision settings remain unverified. The v1.1 validation-only search and the separately reported KPGT-matched grid are described in the [training instructions](../README.md#scaffold-model-selection).

## Historical workbook scores

The published workbook is `KITE-1.1/Result.xlsx` in the software ZIP. Its FreeSolv UMAP RMSEs in `ablation!A109:A111` are 2.330, 1.122 and 0.619. Their mean is 1.357 kcal/mol. The v1.1 summary in `A112` reads 1.389. The [workbook in this checkout](../Result.xlsx) carries the corrected mean. [Archived v1.1 workbook](https://github.com/Nhhuyd20/KITE/blob/v1.1/Result.xlsx)

BACE and MetStab are reported as ROC-AUC on a unitless 0–1 scale. ESOL RMSE is in log₁₀ solubility units, with solubility measured in mol/L. [ESOL target definition](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv)

| Historical source | BACE, scaffold-0 | MetStab, scaffold-0 | ESOL, scaffold-2 |
| --- | --- | --- | --- |
| July paper workbook, `9a3d190`, `Result Ablation score.xlsx`, sheet `Full score` | 0.896 (`A13`) | 0.863 (`F13`) | 0.669 (`B21`) |
| Article analysis, `c8b5e68`, `Wilcoxon/Score-full-eachdata.csv`, method `KITE` | 0.896 (`bace`, split 0) | 0.863 (`mesta`, split 0) | 0.668 (`esol`, split 2) |
| [Code workbook at b99d618](https://github.com/Nhhuyd20/KITE/blob/b99d618a376cf110431956474c990dd54bed23c6/Result.xlsx), sheet `Sheet1` | 0.889 (`A82`) | 0.920 (`F82`) | 0.669 (`B90`) |

The code workbook also contains two different sets of three-split means. The BACE scores 0.889, 0.899 and 0.892 average to 0.893 (`A85`), and the MetStab scores 0.920, 0.955 and 0.872 average to 0.916 (`F85`). The separate summary cells `O82` and `T82` store 0.896 and 0.897, respectively, in agreement with the July paper workbook (`'Full score'!A16` and `F16`). For ESOL, the code workbook mean is 0.721 (`B91`) and the article CSV yields 0.720, both rounded to three decimals. The original full-precision run and trial records are still needed to establish how these differences arose.

FreeSolv hydration free-energy RMSE is reported in kcal/mol. For the scaffold benchmark, the two historical workbooks store the integers 1248, 1423 and 2609 (`'Full score'!A19:A21` and `Sheet1!A88:A90`). The corresponding article CSV rows give 1.248, 1.423 and 2.609 kcal/mol. The workbook cells do not state a unit conversion. These scaffold entries belong to a separate experiment from the UMAP results in `ablation!A109:A112`. [FreeSolv units](https://github.com/MobleyLab/FreeSolv/blob/master/database.txt)

In the current paper checkout, the July workbook is `fig/data/Result Ablation score.xlsx` and the split-score CSV used for Supporting Tables S8 and S9 is `fig/data/Score-full-eachdata.csv`. The seed-22 comparison in `results/r3_5/` used a separate fixed fine-tuning configuration.
