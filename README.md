# AttackWeaver

Paper-derived reference implementation for **“AttackWeaver: Match then Reason
through GNN-LLM Synergy for Provenance-based Threat Hunting.”**

> **Reproduction status.** This checkout implements the unambiguous method
> contracts stated in the current TDSC working manuscript and tests them on
> synthetic fixtures; underspecified operations remain explicit blockers.
> It is not yet a bit-for-bit reproduction of the reported experiments because
> the final annotations, 3,915-sample instruction corpus, paper-aligned
> checkpoints, and five raw runs are not present in the public artifact. See
> [REPRODUCTION.md](REPRODUCTION.md) for the exact boundary.

## What is implemented

| Stage | Paper-aligned behavior | Module |
|---|---|---|
| Graph construction | Directed, typed provenance triples, exact repeated-edge merging, and explicit pruning contracts | `attackweaver.graph` |
| Partition | Process-lineage/resource collaboration weights and weighted Leiden at `gamma=1.0` | `attackweaver.partition` |
| Embedding | Seeded TransE that fits only on training triples; all paper-unspecified choices are required explicitly | `attackweaver.embedding` |
| Match | Five type-aligned GNN layers, 32/16-dimensional node/edge states, learned edge selection, a soft second pass, Hoyer compactness, `lambda=0.3`, and threshold `T=0.4` | `attackweaver.matching` |
| GNN optimization | Adam at `1e-4`, exactly 20 graph pairs per batch, a 500,000-step contract, and resumable model/optimizer/RNG state | `attackweaver.training` |
| End-to-end binding | Lossless raw-event grounding, induced community tensors, graph-bound matching outputs, and match-to-reason conversion | `attackweaver.pipeline` |
| Reason | Matcher-derived node/edge scores, bidirectional traversal over immutable observed triples, one global `K=7` selection per round, `D_max=6`, temporal monotonicity, strict candidate-ID validation, and coverage termination | `attackweaver.reasoning` |
| LoRA data contract | Alpaca-record validation, paper count checks (`2,788 + 1,127 = 3,915`), leakage checks, and SHA-256 manifests | `attackweaver.lora` |
| Evaluation support | Chronological 8:1:1 splits and graph/community/node-level metrics | `attackweaver.splits`, `attackweaver.metrics` |

The original `process/` tree is retained for traceability. It represents an
older prototype and is **not** the current evidence-selector implementation.

The manuscript does not specify the attribute test for “functionally
equivalent” nodes, the non-essential-node policy, the maintenance-relation
allowlist, or the scope/collision policy for Graph Isomorphism Hashing. The
reference package therefore does not invent those simplification rules: exact
same-type parallel-edge merging is active, while dataset-specific node and
structural compression must be supplied and recorded by the reproducer.

## Install

Python 3.9–3.12 is supported, matching the manuscript's implementation version.

```bash
git clone https://github.com/xinguohua/Flash-IDS.git
cd Flash-IDS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
pytest
```

`pyproject.toml` is authoritative for the rebuilt package. The root
`requirements.txt` belongs to the archived prototype and should not be used for
the paper-derived package.

## Offline smoke test

The default demo makes no network or LLM call:

```bash
attackweaver demo
```

To reason over your own observed edges, store one JSON object per line:

```json
{"edge_id":"e1","source":"browser","relation":"WRITE","target":"payload","timestamp":1.0,"score":0.96}
```

Then run:

```bash
attackweaver reason \
  --triples observed.jsonl \
  --report "A downloaded payload executes a shell." \
  --anchor browser \
  --required-relation WRITE \
  --required-relation EXEC
```

The deterministic backend is the offline default. The optional
OpenAI-compatible backend requires an explicit model identifier and reads its
credential from `ATTACKWEAVER_LLM_API_KEY`; copy `.env.example` for the full
environment contract. Never put a credential in source code.

## Configuration and training inputs

Paper-stated constants are recorded in [`configs/paper.json`](configs/paper.json).
The implementation fails closed when a required value is absent from the
manuscript—for example, the TransE dimension, relaxed-Bernoulli temperature,
TransE fit scope/OOV vectors, exact Qwen2.5-14B revision, and LoRA target
modules, seed, sequence length, batch size, and gradient accumulation must be
supplied by the reproducer rather than guessed.

The GNN optimizer accepts caller-constructed batches without inventing the
paper-unspecified graph-pair sampler or BFS policy:

```python
from attackweaver.training import MatchingTrainer, MatchingTrainingConfig

trainer = MatchingTrainer(model, MatchingTrainingConfig(seed=2026))
trainer.fit(batch_factory)  # absolute step -> exactly 20 graph pairs
trainer.save_checkpoint("matching.pt")
```

Checkpoints bind the model/configuration, Adam state, absolute step, and
Python/PyTorch/CUDA RNG states. A stateful `batch_factory` must separately
persist its own sampling state.

Validate a development instruction corpus with:

```bash
attackweaver validate-corpus samples.jsonl \
  --evaluation-manifest evaluation.json \
  --allow-nonpaper-counts
```

Omit `--allow-nonpaper-counts` only for the final corpus; the validator then
requires exactly 2,788 step-selection and 1,127 coverage records. The strict
evaluation-manifest schema is:

```json
{
  "source_ids": ["darpa-e3", "trace315", "optc-day1", "atlas-scenario-7"],
  "record_sha256": []
}
```

Populate `record_sha256` with the 64-hex hashes of held-out evaluation records
and add `record_sha256` to every corpus JSONL row. If the manifest contains any
record hashes but even one corpus row lacks its hash, validation fails closed.
Source identifiers are case- and separator-normalized, and common E3/E5,
CADETS/ClearScope/THEIA/TRACE, OpTC, and ATLAS aliases are blocked even when no
external manifest is supplied.

## Datasets

The manuscript evaluates AttackWeaver on DARPA Transparent Computing E3/E5,
OpTC, and ATLAS. Obtain raw data from the original providers:

- [DARPA Transparent Computing E3](https://github.com/darpa-i2o/Transparent-Computing/blob/master/README-E3.md)
- [DARPA Transparent Computing E5](https://github.com/darpa-i2o/Transparent-Computing/blob/master/README.md)
- [OpTC data](https://github.com/FiveDirections/OpTC-data)
- [ATLAS raw logs](https://github.com/purseclab/ATLAS/tree/main/raw_logs)

Raw audit data alone is not sufficient to regenerate the paper tables. The
query-extractor configuration, report-derived graph pairs, human attack-node
annotations, final paper-aligned checkpoints, and run
manifests are still required.

## Reported results versus regenerated results

The current manuscript reports up to **99.7%** graph-matching accuracy and
averages of **93.21%** attack-node coverage, **57.69%** workload reduction, and
**3.18%** false-positive rate. These are manuscript values, not regenerated
outputs from this checkout. This repository makes that distinction explicit
and does not ship fabricated replacement curves or measurements.

## Repository map

```text
attackweaver/        paper-derived reference package
configs/paper.json   paper constants and explicit unknowns
tests/               synthetic equation, invariant, and CLI tests
website/             versioned HTML used by the project website
process/             archived prototype (legacy)
REPRODUCTION.md      claim and artifact boundary
SECURITY.md          credential and legacy-code guidance
```

## Security and license status

Before running legacy scripts, read [SECURITY.md](SECURITY.md). A credential was
previously committed in repository history; removing it from the current tree
does not revoke it or erase history, so the credential must be rotated.

No explicit open-source license is present in this repository. Public access
therefore does not by itself grant reuse or redistribution rights.
