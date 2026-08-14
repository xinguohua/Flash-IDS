# AttackWeaver complete reproduction protocol

This protocol executes the immutable manuscript from fixed public releases to
typed provenance graphs, expert-reviewed query graphs, raw-log-grounded tuning
records, trained models, all 2,220 RQ1--RQ7 runs, five-seed summaries, and
exported tables. Durable artifacts are canonicalized and SHA-256 bound at every
stage.

## 1. Environment

Python 3.9--3.12 is supported. The paper training path uses a CUDA-capable
PyTorch device; host and GPU memory accounting additionally uses `psutil` and
`nvidia-smi`.

```bash
git clone https://github.com/xinguohua/Flash-IDS.git
cd Flash-IDS
git rev-parse HEAD > run-code-commit.txt

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test,experiments,training,llm]'

python -m pytest -q
attackweaver demo
```

`pyproject.toml` is the only dependency declaration. `requirements.txt` is a
compatibility entry that installs this project with the `llm`, `training`,
`experiments`, and `test` extras; it does not maintain a second, conflicting
set of versions. The declared ranges are not a historical environment lock.
The binding procedure below records the versions that are actually installed
for a particular run instead of inventing versions for the manuscript run.

The implementation pins Qwen2.5-14B revision
`97e1e76335b7017d8f67c08a19d103c0504298c9` and GPT-4o model
`gpt-4o-2024-11-20`. Set `ATTACKWEAVER_LLM_API_KEY` only for the GPT-4o comparison
condition.

## 2. Verify the immutable paper contract

```bash
attackweaver validate-scenarios \
  --registry configs/paper_scenarios.json \
  --repository-root . \
  --output run/scenario-plan.json

attackweaver plan-paper-suite \
  --repository-root . \
  --output run/paper-suite.json
```

The canonical plan expands to exactly:

```text
RQ1 240   RQ2 80   RQ3 75   RQ4 1,000
RQ5 150   RQ6 650  RQ7 25   total 2,220
```

Each plan point carries a deterministic `run_id`, five-seed membership,
metrics, entrypoint, and the hashes of all fixed configuration, scenario,
model, explainer, baseline, and reported-result manifests.

## 3. Acquire fixed public sources

The registry pins DARPA Transparent Computing, OpTC, and ATLAS to exact Git
commits. The acquisition command verifies the checkout and emits a source
snapshot.

```bash
attackweaver fetch-public-data \
  --source darpa-transparent-computing \
  --registry configs/public_datasets.json \
  --output-root data/releases

attackweaver fetch-public-data \
  --source optc \
  --registry configs/public_datasets.json \
  --output-root data/releases

attackweaver fetch-public-data \
  --source atlas \
  --registry configs/public_datasets.json \
  --output-root data/releases
```

The eight release identifiers are:

```text
e3-trace  e3-theia  e3-cadets  e3-clearscope
e5-theia  e5-cadets optc       atlas
```

For every paper view, bind the exact raw files and time/filter slice. Example:

```bash
attackweaver ingest-release e3-trace \
  --registry configs/dataset_releases.json \
  --input data/releases/e3-trace/events-01.jsonl \
  --input data/releases/e3-trace/events-02.jsonl \
  --source-root data/releases/e3-trace \
  --slice run/slices/e3-trace.json \
  --output run/events/e3-trace.jsonl \
  --manifest run/events/e3-trace.manifest.json
```

DARPA inputs are parsed as CDM18/CDM20 Avro JSONL with UUID type resolution
and both predicate-object slots. OpTC uses native JSONL/CSV fields. ATLAS uses
typed DOT nodes and edges. Every normalized event retains source path, record
number, native ID, actor/object type, relation, timestamp, and source hash.

## 4. Construct canonical provenance graphs

```bash
attackweaver build-graph \
  --events run/events/e3-trace.jsonl \
  --namespace darpa-e3-trace \
  --maintenance-relation LOG_CLEANUP \
  --output run/graphs/e3-trace.json \
  --manifest run/graphs/e3-trace.manifest.json
```

The graph builder preserves typed direction, merges only identical
head/relation/tail parallel edges, rejects unsupported directions, and assigns
stable node/edge identities. `hunt` subsequently applies the verified
functional-node, maintenance, and exact-isomorphism simplification contract in
`configs/simplification.json`.

## 5. Extract and review report query graphs

```bash
attackweaver extract-query \
  --report-file data/reports/scenario-001.txt \
  --config configs/report_extractor.json \
  --output run/queries/scenario-001.extraction.json

attackweaver finalize-query \
  --extraction run/queries/scenario-001.extraction.json \
  --graph run/queries/scenario-001.consensus-graph.json \
  --reviews run/queries/scenario-001.reviews.json \
  --artifact-id scenario-001-query \
  --report-source-id scenario-001-report \
  --audit-source-id e3-trace-scenario-001 \
  --audit-sha256 "$AUDIT_SHA256" \
  --output run/queries/scenario-001.query-artifact.json

attackweaver verify-query \
  run/queries/scenario-001.query-artifact.json \
  --output run/queries/scenario-001.verification.json
```

The review package contains three distinct, caller-supplied reviewer
identities with role `doctoral_researcher_in_system_security`, three distinct
independent review digests, the same report/audit/extraction/final-graph
hashes, explicit attack nodes and edges, unanimous approval, and one consensus
hash. Validation checks every edge against the canonical graph and every
review field against the final consensus.

Each independent digest must identify the exact canonical-JSON-plus-newline
bytes of an `attackweaver-independent-query-review.v1` record. That record
contains the scenario and reviewer identity/role, report and audit source
identities and hashes, extraction hash, independently selected attack nodes and
edges, an `approve` or `revise` verdict, a non-empty rationale, and its
recomputed `record_sha256`. The bundle verifier rejects symlinks and checks the
record against its manifest binding and corresponding final expert record. An
`approve` graph must equal the final verified attack graph; a `revise` graph
may differ but every edge endpoint must remain inside its declared node set.
These hashes establish integrity and cross-artifact binding, not reviewer
identity or a digital signature.

After all 26 scenario artifacts are finalized, verify exact registry coverage,
canonical ordering, 26 unique query artifacts, and 78 unique independent
review records in one bundle:

```bash
attackweaver verify-query-bundle \
  --manifest run/query-review/query-review-bundle.json \
  --repository-root . \
  --artifact-root run/query-review \
  --output run/query-review/query-bundle-verification.json
```

The manifest follows `schemas/query_review_bundle.schema.json`; independent
review records follow `schemas/independent_query_review.schema.json`. The
receipt binds every query, graph, consensus, independent-review file and record
hash, final review record, source registry, and bundle hash.

## 6. Materialize the 26 scenario ground truths

First rebuild and verify the annotation catalog:

```bash
attackweaver catalog-ground-truth \
  --source-root data/ground_truth/orthrus \
  --output-dir run/ground-truth-catalog
```

For each ordered scenario, bind the source annotation or reviewed projection
to its complete canonical candidate domain:

```bash
attackweaver materialize-ground-truth \
  --annotations data/ground_truth/catalog/attack_node_annotations.jsonl \
  --scenario-id E3-THEIA/node_Firefox_Backdoor_Drakon_In_Memory \
  --graph run/graphs/e3-theia-scenario-001.json \
  --dataset-sha256 "$DATASET_SHA256" \
  --graph-pair-labels run/reviews/scenario-001.graph-pair-labels.json \
  --edge-labels run/reviews/scenario-001.edge-labels.json \
  --output run/ground-truth/paper-001.json
```

For a reviewed-subscenario projection, supply the human-reviewed candidate
slice and then materialize the paper scenario. The commands verify that the
slice is an exact subgraph of the canonical scenario graph and bind it to the
released evidence contract; they do not infer or invent the reviewed slice.

```bash
attackweaver build-reviewed-candidate-domain \
  --registry configs/paper_scenarios.json \
  --repository-root . \
  --scenario-id paper-003-e3-theia-phishing-link-attack \
  --graph run/graphs/e3-theia-scenario-003.json \
  --candidate-graph run/reviews/paper-003.candidate-graph.json \
  --dataset-sha256 "$DATASET_SHA256" \
  --output run/reviews/paper-003.candidate-domain.json

attackweaver materialize-reviewed-ground-truth \
  --registry configs/paper_scenarios.json \
  --repository-root . \
  --scenario-id paper-003-e3-theia-phishing-link-attack \
  --candidate-domain run/reviews/paper-003.candidate-domain.json \
  --query-artifact run/queries/paper-003.query-artifact.json \
  --graph run/graphs/e3-theia-scenario-003.json \
  --dataset-sha256 "$DATASET_SHA256" \
  --graph-pair-labels run/reviews/paper-003.graph-pair-labels.json \
  --edge-labels run/reviews/paper-003.edge-labels.json \
  --output run/ground-truth/paper-003.json
```

The five projection contracts additionally bind the official report section,
fixed raw-window sources, timestamps/timezone, targets, IOCs, slice rule,
candidate domain, reviewed query graph, and three reviewer digests. The
materializer proves that attack nodes belong to the candidate domain and that
attack edges exist in the canonical graph with annotated endpoints.

## 7. Materialize the instruction corpus

The released deterministic construction layer can be rebuilt and validated:

```bash
attackweaver build-corpus \
  --source-dir data/instruction_corpus/source \
  --evaluation-manifest run/evaluation-exclusion.json \
  --seed 2025 \
  --output-dir run/corpus-v1

attackweaver validate-corpus \
  run/corpus-v1/attackweaver_instruction_corpus.jsonl \
  --evaluation-manifest run/evaluation-exclusion.json
```

The strict paper materializer constructs the raw-log-grounded v2 layer:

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

Paper mode requires exactly 2,788 step-selection and 1,127 coverage records.
Each construction record binds report byte evidence, technique IDs, candidate
triples/paths, raw record IDs and byte spans, normalized events, canonical edge
IDs, and continuous traversal direction. Evaluation exclusion checks source,
report, raw snapshot/file/window/record, graph, query, and instruction hashes
against all 26 scenarios.

## 8. Build graph pairs and the chronological split

```bash
attackweaver build-benign-pair \
  --pair-id benign-000001 \
  --query-graph run/graphs/benign-query-source.json \
  --candidate-graph run/graphs/benign-candidate-source.json \
  --query-source-id benign-window-q \
  --candidate-source-id benign-window-c \
  --query-bfs-config configs/bfs_query.json \
  --candidate-bfs-config configs/bfs_candidate.json \
  --vf2-config configs/vf2_label.json \
  --output run/pairs.jsonl --append

attackweaver build-report-pair \
  --pair-id report-000001 \
  --query-artifact run/queries/scenario-001.query-artifact.json \
  --attack-graph run/graphs/e3-trace-scenario-001.json \
  --attack-source-id e3-trace-scenario-001 \
  --attack-source-sha256 "$ATTACK_SOURCE_SHA256" \
  --candidate-bfs-config configs/bfs_candidate.json \
  --label-config configs/report_pair_label.json \
  --output run/pairs.jsonl --append

attackweaver make-chronological-pair-split \
  --pairs run/pairs.jsonl \
  --output run/pair-split.json
```

The split sorts true source timestamps and fixes 80%/10%/10% membership before
training. Benign labels use typed, directed VF2; report pairs bind the verified
three-review consensus.

Before treating a checkout as a complete released paper artifact, run the
readiness check over the released pairs, reviews, and evidence bundle:

```bash
attackweaver validate-release-readiness \
  --repository-root . \
  --artifact-root . \
  --graph-pairs release/graph-pairs.jsonl \
  --pair-split release/pair-split.json \
  --query-bundle release/query-review/query-review-bundle.json \
  --output release/readiness.json
```

The command verifies the annotation registry, graph-pair and split hashes,
chronological evidence, labeling configurations, all 26 query artifacts and 78
review records, and every report pair's binding to the released query bundle.
It emits a content-addressed readiness receipt only after the complete release
inventory and every cross-artifact binding have been independently replayed.

## 9. Train TransE, AttackWeaver, five baselines, and Qwen LoRA

Fit TransE over every unlabeled provenance/query graph in the run vocabulary:

```bash
attackweaver train-transe \
  --graph run/graphs/e3-trace.json \
  --graph run/graphs/e3-theia.json \
  --config configs/paper.json \
  --device cuda \
  --output run/models/transe.pt \
  --manifest run/models/transe.manifest.json
```

Train the five-layer evidence matcher. `--max-steps` executes a bounded segment;
`--resume-from` restores model, optimizer, sampler, absolute step, and RNG
state until the paper-fixed 500,000 steps complete.

```bash
attackweaver train-matcher \
  --pairs run/pairs.jsonl \
  --split run/pair-split.json \
  --transe run/models/transe.pt \
  --config configs/paper.json \
  --seed 2026 \
  --device cuda \
  --matcher-output run/models/attackweaver-matcher.pt \
  --joint-checkpoint run/models/attackweaver-training.pt \
  --manifest run/models/attackweaver-matcher.manifest.json
```

Train and evaluate every baseline by substituting each JSON file in
`configs/baselines/`:

```bash
attackweaver train-baseline \
  --pairs run/pairs.jsonl \
  --split run/pair-split.json \
  --transe run/models/transe.pt \
  --baseline-config configs/baselines/poirot.json \
  --training-config configs/baselines/training.json \
  --checkpoint run/models/poirot.pt \
  --manifest run/models/poirot.manifest.json

attackweaver predict-baseline \
  --pairs run/pairs.jsonl \
  --split run/pair-split.json \
  --transe run/models/transe.pt \
  --checkpoint run/models/poirot.pt \
  --manifest run/models/poirot.manifest.json \
  --partition test \
  --device cuda \
  --output run/predictions/poirot-test.json \
  --metrics-output run/predictions/poirot-test.metrics.json
```

APT-CGLP additionally accepts `--report-embeddings` for its report encoder
artifact. All five inference paths execute their trained forward computation
and emit hash-bound per-pair, node, and edge predictions plus metrics.

```bash
attackweaver materialize-runtime-protocol \
  --corpus run/corpus-v2/attackweaver_instruction_corpus_v2.jsonl \
  --corpus-provenance run/corpus-v2/corpus_v2_provenance.jsonl \
  --review-annotations run/reviews/runtime-protocol-annotations.jsonl \
  --reasoning-config configs/paper.json \
  --runtime-observations run/reviews/runtime-observations.jsonl \
  --output run/corpus-v2/runtime-protocol.jsonl

attackweaver train-lora \
  --corpus run/corpus-v2/attackweaver_instruction_corpus_v2.jsonl \
  --runtime-protocol run/corpus-v2/runtime-protocol.jsonl \
  --corpus-provenance run/corpus-v2/corpus_v2_provenance.jsonl \
  --evaluation-manifest run/evaluation-exclusion.json \
  --config configs/lora_qwen2.5-14b.json \
  --output-dir run/models/qwen2.5-14b-attackweaver-lora
```

`runtime-protocol-annotations.jsonl` has one exact-schema review row per corpus
sample, with `format_version` set to
`attackweaver-runtime-protocol-review-v3` and the checked-in schema at
`schemas/runtime_protocol_review.schema.json`. Each row binds `sample_id`,
`record_sha256`, `evidence_sha256`, `review_id`, `reviewer_id`, and the exact
`report_text`, plus the complete `reasoning_config_sha256` and
`runtime_observations_sha256`. Selection rows bind
`selection_limit` to `reasoning.top_k` and provide, for every A--D label, the
normalized event, explicit forward/reverse traversal, and a complete parent
path (`candidate_path_id`, anchor, and one event ID per path step) in
`selection_option_bindings`. Coverage rows provide one selected event per
provenance path step in
`coverage_path_event_ids`, `coverage_report_step_ids`, and
`coverage_support_event_ids_by_step`; fields for the other task are `null`.
`annotation_sha256` is SHA-256 over canonical JSON (UTF-8, sorted keys, compact
separators) after removing `annotation_sha256`.

`runtime-observations.jsonl` follows
`schemas/runtime_observation.schema.json`. Every row is tied to one sample and
one candidate or provenance-path step, and binds the normalized event,
canonical edge, exact corpus-v2 event-binding hash, timestamp provenance state,
the path anchor score where applicable, three measured importance scores,
scoring run/config/artifact identities, and its own `observation_sha256`. A
null timestamp is accepted only when explicitly marked `source-null`; all
scores used by a prompt are required finite measurements. The review row binds
the complete observation file, so these values are not materializer defaults.

The materializer validates the report-span hash and every
option--candidate--event or path-step--event join, then reconstructs the exact
system/user messages consumed by training. It fails on a missing review row,
missing coverage semantics, a forged event, a changed annotation hash, or an
existing output with different bytes. Candidate triples alone do not prove a
runtime parent path or traversal. A selection review must therefore reference
a complete path already present in that sample's corpus-v2 provenance; a row
without such a path cannot be materialized. Corpus-v2 does not retain runtime
timestamps or matcher scores, so they must be supplied by the independently
hash-bound runtime-observation artifact. Missing observations, altered record
hashes, or event/context/source bindings absent from corpus-v2 are rejected.
The subsequent loader rechecks the corpus/provenance/runtime join, and the
trainer rejects standalone self-signed rows or legacy-only A--D/True--False
supervision.

## 10. Run end-to-end threat hunting

Local paper-default Qwen inference:

```bash
attackweaver hunt \
  --report-file data/reports/scenario-001.txt \
  --query-artifact run/queries/scenario-001.query-artifact.json \
  --events run/events/e3-trace.jsonl \
  --transe run/models/transe.pt \
  --matcher run/models/attackweaver-matcher.pt \
  --ground-truth run/ground-truth/paper-001.json \
  --community-pair-map run/pairs/community-pair-map.json \
  --backend local \
  --adapter run/models/qwen2.5-14b-attackweaver-lora \
  --simplification-config configs/simplification.json \
  --gamma 1.0 --top-k 7 --max-depth 6 --seed 2026 \
  --device cuda \
  --host-memory-policy required \
  --gpu-memory-policy required \
  --nvidia-smi-policy required \
  --nvidia-smi-binary nvidia-smi \
  --prediction-output run/predictions/paper-001-seed-2026.json \
  --output run/hunts/paper-001-seed-2026.json
```

GPT-4o comparison:

```bash
attackweaver hunt \
  --report-file data/reports/scenario-001.txt \
  --query-artifact run/queries/scenario-001.query-artifact.json \
  --events run/events/e3-trace.jsonl \
  --transe run/models/transe.pt \
  --matcher run/models/attackweaver-matcher.pt \
  --backend openai \
  --remote-config configs/gpt4o_2024-11-20.json \
  --input-cost-per-million-usd "$GPT4O_INPUT_RATE" \
  --output-cost-per-million-usd "$GPT4O_OUTPUT_RATE" \
  --output run/hunts/paper-001-gpt4o-seed-2026.json
```

Each run records partition/search/reconstruction stage duration, peak host RSS,
CUDA allocated/reserved peaks, `nvidia-smi` used-memory peak, prompts, validated
candidate selections, reasoning usage, tokens, calls, and API cost inputs.

## 11. Execute RQ2--RQ7

RQ2 runs the same trained pair through GNNExplainer, PGExplainer, and CGIB;
AttackWeaver's learned selector is scored by the same edge ROC-AUC metric.

```bash
attackweaver explain-pair \
  --method gnnexplainer \
  --pairs run/pairs.jsonl \
  --split run/pair-split.json \
  --pair-id report-000001 \
  --transe run/models/transe.pt \
  --matcher run/models/attackweaver-matcher.pt \
  --config configs/explainers/gnnexplainer.json \
  --device cuda \
  --output run/rq2/gnnexplainer-report-000001.json
```

RQ3 and RQ4 use a strict evaluator protocol. The evaluator receives a JSON
run specification on stdin and returns exactly the requested finite metrics as
JSON on stdout. Checkpoints resume by `run_id` and reject code/config/asset or
evaluator drift.

```bash
attackweaver run-rq3 \
  --dataset-id E3-Trace --seed 2026 \
  --assets run/evaluator-assets.json \
  --backend-budget run/backend-budget.json \
  --evaluator "$RQ3_MEASUREMENT_COMMAND" \
  --checkpoint run/rq3/checkpoint.json \
  --long-output run/rq3/records.json

attackweaver run-rq4 \
  --paper-config configs/paper.json \
  --dataset-id E3-Trace --seed 2026 \
  --assets run/evaluator-assets.json \
  --backend-budget run/backend-budget.json \
  --evaluator "$RQ4_MEASUREMENT_COMMAND" \
  --checkpoint run/rq4/checkpoint.json \
  --long-output run/rq4/records.json
```

RQ7 applies actual graph transformations. Benign camouflage adds eligible
observed benign edges; IOC dilution removes eligible query-graph IOC edges.
Both emit a perturbation manifest used by scenario evaluation.

```bash
attackweaver apply-benign-camouflage \
  --provenance-graph run/graphs/e3-trace-scenario-001.json \
  --benign-graph run/graphs/e3-trace-benign.json \
  --eligible-edge-ids run/rq7/benign-edge-ids.json \
  --percentage 30 --seed 2026 \
  --output run/rq7/camouflage-30.json

attackweaver apply-ioc-dilution \
  --query-artifact run/queries/scenario-001.query-artifact.json \
  --eligible-edge-ids run/rq7/ioc-edge-ids.json \
  --percentage 50 --seed 2026 \
  --output run/rq7/dilution-50.json
```

## 12. Execute the complete 2,220-point suite

The universal suite runner verifies the plan digest and all fixed input hashes,
then executes every point through the first-party routing adapter. The routing
manifest maps RQ/method/condition selectors to real measurement argument
vectors; the asset manifest binds every checkpoint, graph, query, ground truth,
prompt, and backend budget by SHA-256. The adapter selects exactly one route,
executes with `shell=False`, validates the exact planned metrics, and verifies
the measured artifact bytes before returning a result. The suite checkpoints
atomically and resumes by deterministic run ID.

```bash
attackweaver run-paper-suite \
  --plan run/paper-suite.json \
  --repository-root . \
  --evaluator "$VIRTUAL_ENV/bin/python" \
  --evaluator-arg scripts/evaluate_paper_cell.py \
  --evaluator-arg=--routing \
  --evaluator-arg run/paper-cell-routing.json \
  --evaluator-arg=--assets \
  --evaluator-arg run/paper-cell-assets.json \
  --evaluator-arg=--repository-root \
  --evaluator-arg . \
  --evaluator-arg=--asset-root \
  --evaluator-arg run/workspace \
  --evaluator-id attackweaver-paper-evaluator-v1 \
  --evaluator-timeout 86400 \
  --checkpoint run/paper-suite.checkpoint.json \
  --long-output run/paper-suite.records.json
```

`--max-runs N` performs a bounded resumable segment. Repeating the command
continues from the checkpoint until all 2,220 points are complete.

## 13. Score scenarios and aggregate five seeds

```bash
attackweaver evaluate-scenario \
  --ground-truth run/ground-truth/paper-001.json \
  --prediction run/predictions/paper-001-seed-2026.json \
  --output run/evaluations/paper-001-seed-2026.json

attackweaver aggregate-scenarios \
  --evaluations run/evaluations/seed-2026.json \
  --measurements run/measurements/seed-2026.json \
  --output run/records/seed-2026.json

attackweaver summarize-runs \
  run/records \
  --output-dir run/summary
```

The aggregator accepts exactly seeds 2026--2030, computes means and sample
standard deviations for effectiveness metrics, and retains raw scenario
predictions, stage timings, resource samples, perturbation identity, backend
usage, and cost-rate inputs.

Export and independently verify the completed paper-suite evidence bundle:

```bash
python scripts/aggregate_paper_suite.py aggregate \
  --records run/paper-suite.records.json \
  --output run/paper-suite.aggregate.json

python scripts/aggregate_paper_suite.py export \
  --aggregate run/paper-suite.aggregate.json \
  --ledger run/paper-suite.checkpoint.json \
  --records run/paper-suite.records.json \
  --plan run/paper-suite.json \
  --repository-root . \
  --output-dir run/paper-suite-evidence-bundle

python scripts/aggregate_paper_suite.py verify \
  --bundle run/paper-suite-evidence-bundle \
  --expected-bundle-sha256 "$PUBLISHED_BUNDLE_SHA256"
```

The bundle contains the canonical plan, ledger, long-form records, aggregate,
and, for every plan point, the exact evaluator request, raw observation
evidence, and derived measurement. Its portable index uses only relative paths
and binds each file to the run ID, specification hash, ledger record hash, byte
hash, and exact manifest inventory. Verification rejects missing, extra,
linked, escaped, or modified files, reconstructs every run specification,
revalidates the request/route/manifest/input-hash contract, derives metrics
again from item-level labels, scores, counts, and resource snapshots, and then
recomputes records and five-seed aggregates.
Supplying the separately published bundle digest anchors these structural and
content checks to the intended release instead of trusting a self-resealed
manifest.

This is an execution-evidence bundle, not a second distribution of the source
datasets, model checkpoints, prompts, or evaluator binaries. Those external
assets remain identified by the hashes captured in the plan and requests; the
portable verifier establishes the path from the retained per-run raw
observations to reported metrics without claiming to rerun the original
models.

## 14. Single-command acquisition-to-export workflow

The 29-node template declares three pinned source acquisitions, all eight
release ingestions and graphs, the 26-query/78-review gate, raw-log corpus
materialization, independent five-seed TransE/matcher/baseline/Qwen training,
the 2,220-point suite,
five-seed aggregation, and the final hash bundle. First bind every external
workspace file and directory to its measured digest; the resulting sealed
workflow is directly executable. The runner uses argument vectors without a
shell, writes atomic state, verifies each artifact before marking the stage
complete, and resumes from the first pending node.

Binding also inventories every `attackweaver/**/*.py` and `scripts/**/*.py`
file plus `pyproject.toml`, records their sizes and SHA-256 values in a
canonical source-tree manifest, and seals that manifest into the workflow
digest. Planning a bound workflow, starting it, each stage transition, and
resume all recompute the complete inventory. Any added, removed, linked, or
modified execution source fails closed before further results are accepted.

The same binding captures a strict execution-environment snapshot: the exact
Python executable path and binary SHA-256, implementation/version/compiler,
OS and architecture, every installed distribution name and version, and the
observed Torch, CUDA build/availability, cuDNN, MPS, GPU, NVIDIA driver, and
`nvidia-smi` state. Unavailable probes are represented explicitly as
`unavailable` or `error`, never as a claimed GPU version. The full snapshot and
its SHA-256 are embedded in the bound workflow; the state file repeats that
digest. Planning, execution, every step boundary, and resume recapture the
environment and reject package, interpreter, platform, or accelerator drift.
This attests the newly bound execution only; it is not evidence that the
manuscript was originally run in that environment.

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
  --plan

attackweaver reproduce-paper \
  --spec run/reproduction-workflow.bound.json \
  --workspace-root run/workspace \
  --state run/reproduction-state.json \
  --repository-root . \
  --resume
```

Use the command's planning mode to inspect the complete DAG and its review/data
gates before compute begins; then run the same specification to completion.

## 15. Result identity

`results/reported/` is the structured manuscript-reported reference layer:
296 rows plus RQ3, RQ4, RQ5, and RQ7 source tables and figures. Its manifest
binds every file to the manuscript SHA-256. The master table and exact source
views carry `manuscript_reported_aggregate`; the eight RQ4 carousel assets use
file-level provenance, with E3-Trace preserving the exact 25 paper points and
the other seven classified as paper-aligned normalized companions. Their input
hashes, anchor formula, and `independent_sensitivity_measurement: false`
declaration are recorded in `results/reported/rq4/by_dataset/provenance.json`.

Regenerated execution writes to `run/` and retains a separate provenance class.
This guarantees that paper reference values, fresh measurements, model
artifacts, reviewer attestations, and source annotations remain independently
auditable while sharing the same method configuration and metric definitions.
