# AttackWeaver

Code and supplementary materials for **“AttackWeaver: Match then Reason
through GNN–LLM Synergy for Provenance-based Threat Hunting.”**

Project page: <https://sites.google.com/view/attackweaver/home>

## Installation

AttackWeaver supports Python 3.9–3.12.

```bash
git clone https://github.com/xinguohua/Flash-IDS.git
cd Flash-IDS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test,experiments]'
```

Install `.[training]` for Qwen LoRA training and `.[llm]` for the GPT-4o
backend.

## Quick start

```bash
attackweaver demo
python -m pytest -q
```

## Paper resources

| Resource | Location |
|---|---|
| Main implementation | [`attackweaver/`](attackweaver/) |
| Paper configuration | [`configs/paper.json`](configs/paper.json) |
| Prompt templates | [`attackweaver/prompts.py`](attackweaver/prompts.py) |
| Graph-pair construction | [`attackweaver/pairs.py`](attackweaver/pairs.py) |
| Graph-pair labels | [`configs/report_pair_label.json`](configs/report_pair_label.json) |
| Attack annotations | [`data/ground_truth/`](data/ground_truth/) |
| Result and figure files | [`results/reported/`](results/reported/) |

## Reproduction

See [`REPRODUCTION.md`](REPRODUCTION.md) for dataset preparation, training,
evaluation, and figure-generation commands. The paper configuration is fixed
in [`configs/paper.json`](configs/paper.json).

## Repository structure

```text
attackweaver/       implementation
configs/            experiment configurations
data/               annotations and released metadata
results/reported/   result tables and figures
scripts/            data and figure utilities
tests/              tests
```

Third-party datasets are governed by their original licenses. Source and
license information is listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
