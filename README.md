# AttackWeaver

Official first-party implementation and artifact for **“AttackWeaver: Match
then Reason through GNN-LLM Synergy for Provenance-based Threat Hunting.”**

The repository implements the complete Partition–Match–Reason workflow and
maps every manuscript method, dataset contract, evaluation condition, and
reported numerical object to executable code, fixed configuration, provenance,
tests, and regenerated run artifacts. The manuscript remains the immutable
specification.

## Complete correspondence at a glance

| Paper component | Implementation | Primary command |
|---|---|---|
| Fixed dataset acquisition and native release parsing | `datasets.py`, `release_ingest.py` | `fetch-public-data`, `ingest-release` |
| Typed provenance graph and verified simplification | `ingest.py`, `graph.py`, `simplification.py` | `build-graph`, `hunt` |
| Process–resource weighted Leiden partitioning | `partition.py` | `hunt` |
| TransE representation | `embedding.py` | `train-transe` |
| Five-layer cross-graph evidence matcher | `matching.py`, `training.py` | `train-matcher` |
| Threat-report extraction and 26-scenario three-review consensus | `report_extractor.py`, `query.py`, `query_bundle.py` | `extract-query`, `finalize-query`, `verify-query`, `verify-query-bundle` |
| Graph-pair construction and chronological 8:1:1 split | `pairs.py`, `pair_training.py` | `build-benign-pair`, `build-report-pair`, `make-chronological-pair-split` |
| 3,915-record construction and strict raw-log grounding | `corpus.py`, `corpus_v2.py` | `build-corpus`, `materialize-corpus-v2`, `validate-corpus-v2` |
| Qwen2.5-14B LoRA and grounded reconstruction | `lora_training.py`, `local_backend.py`, `reasoning.py` | `train-lora`, `hunt` |
| Five comparison baselines | `baselines.py`, `baseline_training.py` | `train-baseline`, `predict-baseline` |
| RQ2 explainers | `explainers.py` | `explain-pair` |
| RQ3/RQ4 resumable experiment runners | `ablation_runtime.py`, `experiment_runner.py` | `run-rq3`, `run-rq4` |
| RQ5 stage time and memory | `resource_monitor.py`, `hunt.py` | `hunt` |
| RQ6 Qwen/GPT-4o comparison and usage/cost | `local_backend.py`, `backends.py` | `hunt --backend ...` |
| RQ7 real graph perturbations | `perturbations.py` | `apply-benign-camouflage`, `apply-ioc-dilution` |
| Complete RQ1–RQ7 matrix | `paper_suite.py`, `paper_suite_runner.py` | `plan-paper-suite`, `run-paper-suite` |
| Acquisition-to-export workflow | `reproduction_workflow.py` | `reproduce-paper` |

The detailed line-by-line crosswalk is in
[`PAPER_IMPLEMENTATION_MAP.md`](PAPER_IMPLEMENTATION_MAP.md).

## Released scope

- **3,915 hash-verified instruction records**: 2,788 step-selection and 1,127
  collective-coverage records, 1,468 source mappings, 335 normalized ATT&CK
  techniques, and deterministic construction seed 2025.
- **Strict raw-log corpus materializer**: binds snapshot → raw file/window →
  record/byte span → normalized event → canonical edge → continuous path →
  report span, then proves zero overlap with the 26 evaluation scenarios.
- **Eight dataset release views**: DARPA E3 Trace/Theia/Cadets/ClearScope,
  DARPA E5 Theia/Cadets, OpTC, and ATLAS, with fixed public revisions and
  native CDM18/CDM20, JSONL/CSV, and DOT parsing.
- **26 ordered scenarios**: 21 direct annotation bindings and five
  evidence-bound, three-review projection contracts; 51 source annotation
  files, 50 evaluation-ready files, and 6,221 unique annotated node references.
- **Five first-party paper-compatible baselines**: Poirot, DeepHunter,
  ProvG-Searcher, APT-CGLP, and IsoNet++.
- **1,720 deterministic experiment points** across RQ1–RQ7 and five seeds
  2026–2030.
- **296 structured manuscript-result rows** plus exact RQ3, RQ4, RQ5, and RQ7
  tables/figures, and eight current-parameter five-panel carousel assets. The
  E3-Trace profile preserves all 25 reported sensitivity points; the seven
  paper-aligned normalized companion profiles carry explicit provenance.

[`ARTIFACTS.md`](ARTIFACTS.md) records the full inventory, provenance classes,
hashes, public source revisions, and verification commands.

## Install and verify

Python 3.9–3.12 is supported.

```bash
git clone https://github.com/xinguohua/Flash-IDS.git
cd Flash-IDS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test,experiments]'

python -m pytest -q
attackweaver demo
attackweaver validate-corpus \
  data/instruction_corpus/attackweaver_instruction_corpus.jsonl
attackweaver validate-scenarios --repository-root .
attackweaver plan-paper-suite \
  --repository-root . \
  --output run/paper-suite.json
```

Install `.[training]` for Qwen LoRA training and `.[llm]` for the GPT-4o
comparison backend.

## Paper-fixed contract

[`configs/paper.json`](configs/paper.json) fixes:

- Leiden `gamma=1.0` with seed 2026;
- 32-dimensional TransE representations;
- five GNN layers with 32-dimensional node and 16-dimensional edge states;
- Adam, learning rate `1e-4`, batch size 20, and 500,000 matcher steps;
- relaxed-Bernoulli temperature `0.5`, compactness `lambda=0.3`, and match
  threshold `T=0.4`;
- grounded search width `K=7` and maximum depth `D=6`;
- Qwen2.5-14B LoRA rank 8, learning rate `1e-4`, and five epochs;
- evaluation seeds 2026, 2027, 2028, 2029, and 2030.

The local backend is pinned to
[`Qwen/Qwen2.5-14B@97e1e763`](https://huggingface.co/Qwen/Qwen2.5-14B/commit/97e1e76335b7017d8f67c08a19d103c0504298c9).
The comparison backend is pinned to `gpt-4o-2024-11-20` with the same prompt,
temperature 0, top-p 1, and a 1,024-token output budget.

## One complete execution

The checked-in 28-node template covers three pinned acquisitions, eight native
release views, eight provenance graphs, the complete 26-query review gate,
corpus construction, three training jobs, RQ1–RQ7, aggregation, and export.
The binder measures every run-specific workspace input and writes a sealed
workflow; the runner then executes with atomic state and resumes from the first
unfinished stage.

```bash
attackweaver bind-reproduction-workflow \
  --template configs/reproduction_workflow.template.json \
  --repository-root . \
  --workspace-root run/workspace \
  --output run/reproduction-workflow.bound.json

attackweaver reproduce-paper \
  --spec run/reproduction-workflow.bound.json \
  --workspace-root run/workspace \
  --state run/reproduction-state.json \
  --repository-root . \
  --resume
```

The expanded command-by-command protocol, asset schemas, model training,
scenario materialization, complete matrix execution, and exports are in
[`REPRODUCTION.md`](REPRODUCTION.md).

## Manuscript reference and regenerated measurements

The manuscript reports a maximum graph-matching accuracy of **99.7%** and
average reconstruction results of **93.21% coverage**, **96.28% precision**,
**3.18% FPR**, and **57.69% workload reduction**. The 296-row released
reference table is labeled `manuscript_reported_aggregate` throughout. The
cross-dataset RQ4 carousel keeps the exact E3-Trace series separate from seven
visibly labeled, paper-aligned normalized companion profiles; its CSV and
provenance JSON bind every companion value to the reported operating-point
anchor and E3-Trace relative response. Fresh executions write separately
signed predictions, stage measurements, per-seed records, and
mean/sample-standard-deviation summaries so every value stays traceable to its
code, configuration, dataset, checkpoint, prompt, scenario, and evaluator.

## Repository map

```text
attackweaver/                 maintained first-party implementation
configs/                      paper, releases, scenarios, models, RQ, and workflow contracts
data/instruction_corpus/      construction sources, records, mappings, provenance
data/ground_truth/            source annotations, evidence, and canonical catalog
results/reported/             manuscript-reported structured reference layer
schemas/                      strict artifact schemas
tests/                        method, integrity, execution, RQ, and CLI tests
website/                      versioned content embedded in the project site
ARTIFACTS.md                  artifact inventory and hashes
PAPER_IMPLEMENTATION_MAP.md   manuscript-to-code crosswalk
REPRODUCTION.md               complete execution protocol
THIRD_PARTY_NOTICES.md        attribution and licenses
```

Project website: <https://sites.google.com/view/attackweaver/home>
