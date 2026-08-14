# AttackWeaver artifact inventory

This inventory separates the released reference layer, executable
materializers, review-gated inputs, and regenerated measurements while binding
each durable artifact to canonical JSON and SHA-256 identities.

## Immutable specification

The current manuscript is the method and reported-result specification. Its
source digest is:

```text
4f987d3dd01210bab9cfb1699be24c0bba3e5a6972b7e71a6fe57a08955f105e
```

`attackweaver plan-paper-suite` verifies that digest before emitting the
RQ1--RQ7 execution matrix.

## Released instruction-construction layer

The repository publishes a deterministic, hash-verified 3,915-record
instruction-construction scaffold. It contains 2,788 attack-step selections and
1,127 collective-coverage decisions, covers 1,468 report/log mappings and 335
normalized ATT&CK techniques, and uses construction seed 2025.

| Artifact | Records | SHA-256 |
|---|---:|---|
| `data/instruction_corpus/attackweaver_instruction_corpus.jsonl` | 3,915 | `0dcf79d2237a1b5ac0fa6fd6bfb4ab7b2e047b3ca01b31b4fd32fba31249b230` |
| `data/instruction_corpus/corpus_provenance.jsonl` | 3,915 | `fa41dc44a538ed533e373f6371b4397626da7b779992b01648fb3f4792b48a08` |
| `data/instruction_corpus/report_log_mappings.jsonl` | 1,468 | `05851ff971c62a0ecec4277cb0a68e85fa0f3339bf686fed90b6b8c5f1fd8bcc` |
| canonical corpus content | 3,915 | `3a054cbee37a91a523613f0567b26ba715187ca0436af8ef5fdfd8d4d78de397` |

The source records, attribution, stratification, normalization rule, selected
records, transformations, record hashes, and output hashes are recorded in
`data/instruction_corpus/corpus_manifest.json` and
`THIRD_PARTY_NOTICES.md`.

The strict v2 materializer in `attackweaver/corpus_v2.py` constructs the
raw-log-grounded paper corpus from fixed release slices. Every sample binds the
raw snapshot, file and byte span, record hash, normalized event, canonical
edge, continuous provenance path, report span, and evaluation-exclusion
manifest. Paper mode verifies exactly 2,788 + 1,127 records and zero overlap
with all 26 evaluation scenarios.

```bash
attackweaver materialize-corpus-v2 \
  --build-spec run/corpus-v2-build.json \
  --evaluation-manifest run/evaluation-exclusion.json \
  --output-dir run/corpus-v2

attackweaver validate-corpus-v2 \
  --corpus run/corpus-v2/attackweaver_instruction_corpus_v2.jsonl \
  --provenance run/corpus-v2/corpus_v2_provenance.jsonl \
  --manifest run/corpus-v2/corpus_v2_manifest.json \
  --manifest-sha256 run/corpus-v2/corpus_v2_manifest.sha256 \
  --evaluation-manifest run/evaluation-exclusion.json
```

## Dataset acquisition and release ingestion

`configs/public_datasets.json` pins the official source revisions:

| Family | Repository revision |
|---|---|
| DARPA Transparent Computing E3/E5 | `244ae2401032ce92ac3b72f49b8039cae67d60d6` |
| OpTC | `5b108604f11f767aa11ea79ff827595f3fad15fd` |
| ATLAS | `e46096d1947e4f059e73a0ac2b9a9707812fd4bc` |

`configs/dataset_releases.json` defines eight release views: E3 Trace, Theia,
Cadets, and ClearScope; E5 Theia and Cadets; OpTC; and ATLAS. The release
ingestor parses DARPA CDM18/CDM20 Avro JSONL, OpTC JSONL/CSV, and ATLAS DOT,
then binds each exact source file, caller slice, normalized event stream, and
manifest hash.

```bash
attackweaver ingest-release e3-trace \
  --registry configs/dataset_releases.json \
  --input data/raw/e3-trace/events.jsonl \
  --source-root data/raw/e3-trace \
  --slice run/e3-trace-slice.json \
  --output run/e3-trace.events.jsonl \
  --manifest run/e3-trace.ingest.json
```

## Scenario and annotation layer

The evaluation registry contains 26 ordered scenarios: 21 direct annotation
bindings and five evidence-bound subscenario projection contracts. Each
projection binds an official report section, pinned raw-window sources,
timestamps, targets, IOCs, slice rule, candidate domain, canonical graph, and
three independent reviewer digests before ground-truth materialization.

| Artifact identity | Value |
|---|---|
| scenario registry canonical SHA-256 | `b631412c7d506db4642ad387043a06324cd9dafe79ed6fee0dae1e52afedb7a0` |
| annotation catalog canonical SHA-256 | `d25f0a2b1fdb3229e2ef1d6c0f8ec1b461b92a5b506d92a154b43d1d78e29ab1` |
| source annotation files | 51 |
| evaluation-ready annotation files | 50 |
| unique annotated node references | 6,221 |

```bash
attackweaver validate-scenarios \
  --registry configs/paper_scenarios.json \
  --repository-root . \
  --output run/scenario-plan.json

attackweaver catalog-ground-truth \
  --source-root data/ground_truth/orthrus \
  --output-dir run/ground-truth-catalog
```

## Model and review artifacts

All model and expert-review artifacts are produced through fail-closed
commands:

- `train-transe` emits a checkpoint and manifest bound to every fit-scope
  graph, configuration, vocabulary, and seed;
- `train-matcher` emits model, optimizer, sampler, absolute-step, and RNG state
  for deterministic resume through 500,000 steps;
- `train-baseline` emits equivalent bound checkpoints for Poirot, DeepHunter,
  ProvG-Searcher, APT-CGLP, and IsoNet++;
- `train-lora` emits the Qwen2.5-14B adapter, tokenizer, and training manifest;
- `train-paper-seed-bundle` runs all four trainers for seeds 2026--2030,
  enforces CUDA, and publishes one atomically verified bundle whose manifest
  binds every training input and seed-specific checkpoint;
- `extract-query`, `finalize-query`, and `verify-query` emit report-span-grounded
  query graphs only after three distinct reviewer identities, review digests,
  and unanimous consensus validate.
- `verify-query-bundle` proves exact coverage of all 26 ordered scenarios,
  26 unique query artifacts, and 78 byte-distinct canonical independent-review
  JSON records before suite execution. It binds each record to one reviewer,
  scenario, report, audit source, extraction, and final review; an `approve`
  graph must equal the final verified attack graph, while a `revise` graph must
  still have legal endpoints.

The independent-review record and file SHA-256 values prove byte integrity and
cross-artifact consistency only; they do not authenticate reviewer identity or
constitute a digital signature.

The local model is pinned to
`Qwen/Qwen2.5-14B@97e1e76335b7017d8f67c08a19d103c0504298c9`.
The comparison backend is pinned to `gpt-4o-2024-11-20` with temperature 0,
top-p 1, and a 1,024-token output budget.

## Complete experiment matrix

The paper-suite planner emits 2,220 deterministic execution points, each with
a run ID derived from the RQ, condition, method, dataset/scenario, seed,
metrics, entrypoint, schema, and all fixed input hashes.

| RQ | Points | Coverage |
|---|---:|---|
| RQ1 | 240 | six methods, eight dataset views, five seeds |
| RQ2 | 80 | four explainers, four datasets, five seeds |
| RQ3 | 75 | eleven component points plus four partition-CF1 points, five seeds |
| RQ4 | 1,000 | 25 one-factor points, eight release views, five seeds |
| RQ5 | 150 | stage overhead and 10--60 GB scalability, five seeds |
| RQ6 | 650 | 26 scenarios, two LLM backends, five seeds |
| RQ7 | 25 | clean plus 30%/50% camouflage and dilution, five seeds |

Current canonical plan SHA-256:

```text
1aa1e989935bb4ad856f9d9a1c41af4fd11b4a2d3616eb790c1b281d87e65eee
```

Current 29-node reproduction-workflow template SHA-256:

```text
42163bb5558d60f3978c4f8517e2f63489becc3a8e550df4967a16f1f27a05e4
```

```bash
attackweaver plan-paper-suite \
  --repository-root . \
  --output run/paper-suite.json
```

`attackweaver run-paper-suite` consumes that plan through the first-party
`scripts/evaluate_paper_cell.py` adapter. The routing and asset manifests follow
`schemas/paper_cell_routing.schema.json` and
`schemas/paper_cell_assets.schema.json`; they bind every real measurement
command and model/data artifact to the plan SHA-256. The adapter uses one
uniquely matched route, `shell=False`, exact planned metric names, and a
byte-verified output artifact.

## Manuscript-reported numerical layer

`results/reported/` publishes 296 structured manuscript-reported aggregate
rows plus RQ3, RQ4, RQ5, and RQ7 tables and figures. Every master-table row
carries `Provenance_Class=manuscript_reported_aggregate`. The eight-dataset
RQ4 atlas additionally publishes the exact E3-Trace sensitivity view and seven
explicitly labeled paper-aligned normalized companions, with the formula,
input hashes, and file-level provenance stored beside the figures. Regenerated
predictions, measurements, and five-seed summaries use distinct run paths and
carry their own dataset, code, configuration, checkpoint, prompt, scenario,
evaluator, timing, and resource identities.

| Artifact | SHA-256 |
|---|---|
| `results/reported/manuscript_results.csv` | `2f9520eafceb18770d73e90b9c92d568b1eb536ef4a3c34164edb4c44808ba5d` |
| `results/reported/rq4/by_dataset/paper_aligned_profiles.csv` | `e3c71d31ff78ca0b07a88e611cbf7a3f4d683f921703785173966e632030ef9c` |
| `results/reported/rq4/by_dataset/provenance.json` | `386b4612952173bd558d57737a896aec686585b3dd6323a1bc6066f766faaebe` |
| `results/reported/manifest.json` | `30a2823ae0b1bad00af1deba4cd96fef59a2289744e69cbbc0535dc0a8c65964` |

The result manifest binds all 43 released tables, figures, and provenance
payloads to byte lengths, record counts where applicable, SHA-256 digests,
file-level provenance classes, and the manuscript digest.

## Verification

```bash
python -m pytest -q
python -m compileall -q attackweaver
attackweaver validate-corpus \
  data/instruction_corpus/attackweaver_instruction_corpus.jsonl
attackweaver validate-scenarios --repository-root .
attackweaver plan-paper-suite --repository-root . \
  --output run/paper-suite.json
git diff --check
```

For a complete acquisition-to-export execution, follow
`REPRODUCTION.md`. `bind-reproduction-workflow` measures and seals every
run-specific workspace input, the complete first-party source tree, and the
actually observed Python/package/platform/Torch/CUDA environment into the
checked-in 29-node workflow template. `reproduce-paper` revalidates those
bindings while executing all nine stages with atomic resume. An unavailable
CUDA or `nvidia-smi` probe remains explicitly unavailable; no manuscript
hardware version is substituted. The manuscript stays immutable throughout
that protocol.
