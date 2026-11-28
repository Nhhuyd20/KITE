# syntax=docker/dockerfile:1
# The Linux GPU stack in environment-linux-gpu.yml targets linux/amd64.
FROM mambaorg/micromamba:2.3.3@sha256:800e7ade3ffe29c9a9ac2026163131495f8197c3852e572c5835beb4e8a33cd6

ENV DGLBACKEND=pytorch \
    MPLBACKEND=Agg \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/kite

COPY --chown=$MAMBA_USER:$MAMBA_USER environment-linux-gpu.yml /tmp/environment-linux-gpu.yml
RUN micromamba install --yes --name base --channel-priority flexible --file /tmp/environment-linux-gpu.yml \
    && micromamba run -n base python -m pip check \
    && micromamba run -n base python -c 'import dgl, dgllife, matplotlib, rdkit, torch, umap; from torch.utils.tensorboard import SummaryWriter; assert torch.version.cuda == "11.3"; assert dgl.__version__ == "0.7.2"' \
    && micromamba clean --all --yes

WORKDIR /opt/kite
COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/kite
CMD ["bash"]
