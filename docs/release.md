# Release checklist for the KITE revision

## Verify the checkout and the data

1. From a fresh Linux checkout, build the image and run the GPU check described in the [README](../README.md). Run the BACE and FreeSolv preprocessing, one-epoch fine-tuning, and checkpoint evaluation examples inside that image. Record the commit, image tag, GPU model, dependency versions, and the two successful evaluations.
2. Verify the separately prepared data folder with `shasum -a 256 -c SHA256SUMS`. Review its README for checkpoint names, split provenance, and the files still to collect. The main KITE checkpoint in the data folder is `checkpoints/base_64_1e6.pth`. Cite the [original KPGT record](https://doi.org/10.6084/m9.figshare.19914811) for the upstream benchmark CSVs and scaffold splits.
3. Match any additional checkpoint or per-molecule output to the run manifest and final tables before adding it to the data record. Review author names, file descriptions and applicable licenses for the files being uploaded.

## Create two versioned records

- **Data and weights.** Publish a Zenodo data record with the vetted checkpoint files, corpus, UMAP indices, and results. In the KITE README, link to the versioned record and keep the file layout and checkpoint checksum. [Zenodo upload instructions](https://help.zenodo.org/docs/deposit/create-new-upload/)
- **Code.** Enable the public KITE GitHub repository in Zenodo and publish the reviewed `v1.1` release from the tested commit. Link the versioned software DOI to the data record. [Zenodo GitHub integration](https://help.zenodo.org/docs/github/enable-repository/)
- Open both published records and verify access to the expected files. Cite those versioned DOI links in Data Availability and in the reviewer responses.

## Data Availability wording after publication

> The KITE source code, reproduction scripts, and container definition are available at [software DOI]. The KITE pretrained weights, pretraining SMILES, UMAP split indices, and revised results are available at [data DOI]. The original benchmark datasets and scaffold splits are available from the KPGT data release (10.6084/m9.figshare.19914811).

Replace both bracketed placeholders after the DOIs resolve and list the contents actually deposited.
