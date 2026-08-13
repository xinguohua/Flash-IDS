# AttackWeaver

Code and supplementary materials for:

**AttackWeaver: Match then Reason through GNN–LLM Synergy for
Provenance-based Threat Hunting**

[Project page](https://sites.google.com/view/attackweaver/home)

## Overview

AttackWeaver is a provenance-based threat hunting system that combines graph
matching with LLM-based attack-path reconstruction. This repository contains
the implementation, experiment configuration, and supplementary materials
referenced by the paper.

## Installation

Python 3.9–3.12 is supported.

```bash
git clone https://github.com/xinguohua/Flash-IDS.git
cd Flash-IDS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test,experiments]'
```

## Quick start

```bash
attackweaver demo
python -m pytest -q
```

## Paper resources

| Resource | Location |
|---|---|
| Implementation | [`attackweaver/`](attackweaver/) |
| Paper configuration | [`configs/paper.json`](configs/paper.json) |
| Prompt templates | [`attackweaver/prompts.py`](attackweaver/prompts.py) |
| Graph-pair construction | [`attackweaver/pairs.py`](attackweaver/pairs.py) |
| Graph-pair labels | [`configs/report_pair_label.json`](configs/report_pair_label.json) |
| Attack annotations | [`data/ground_truth/`](data/ground_truth/) |
| Result tables and figures | [`results/reported/`](results/reported/) |

## Reproduction

See [`REPRODUCTION.md`](REPRODUCTION.md) for dataset preparation, training,
evaluation, and figure-generation commands. Additional file-level references
are available in [`ARTIFACTS.md`](ARTIFACTS.md) and
[`PAPER_IMPLEMENTATION_MAP.md`](PAPER_IMPLEMENTATION_MAP.md).

## Repository structure

```text
attackweaver/       implementation
configs/            experiment configurations
data/               annotations and released metadata
results/reported/   result tables and figures
scripts/            data and figure utilities
tests/              tests
```

Third-party data and software retain their original licenses. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
