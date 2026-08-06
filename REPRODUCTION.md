# AttackWeaver complete reproduction protocol

This protocol executes the immutable manuscript from fixed public releases to
typed provenance graphs, expert-reviewed query graphs, raw-log-grounded tuning
records, trained models, all 1,720 RQ1--RQ7 runs, five-seed summaries, and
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

The implementation pins Qwen2.5-14B revision
`97e1e76335b7017d8f67c08a19d103c0504298c9` and GPT-4o model
`gpt-4o-2024-11-20`. Set `OPENAI_API_KEY` only for the GPT-4o comparison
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
RQ1 240   RQ2 80   RQ3 75   RQ4 500
RQ5 150   RQ6 650  RQ7 25   total 1,720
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

The manifest follows `schemas/query_review_bundle.schema.json`; the receipt
binds every query, graph, consensus, review record, source registry, and bundle
hash.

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
  --scenario-id paper-001-e3-theia-firefox-backdoor-exploit \
  --graph run/graphs/e3-theia-scenario-001.json \
  --dataset-sha256 "$DATASET_SHA256" \
  --graph-pair-labels run/reviews/scenario-001.graph-pair-labels.json \
  --edge-labels run/reviews/scenario-001.edge-labels.json \
  --output run/ground-truth/paper-001.json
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
attackweaver train-lora \
  --corpus run/corpus-v2/attackweaver_instruction_corpus_v2.jsonl \
  --evaluation-manifest run/evaluation-exclusion.json \
  --config configs/lora_qwen2.5-14b.json \
  --output-dir run/models/qwen2.5-14b-attackweaver-lora
```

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
  --long-output run/rq3/records.jsonl

attackweaver run-rq4 \
  --paper-config configs/paper.json \
  --assets run/evaluator-assets.json \
  --backend-budget run/backend-budget.json \
  --evaluator "$RQ4_MEASUREMENT_COMMAND" \
  --checkpoint run/rq4/checkpoint.json \
  --long-output run/rq4/records.jsonl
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

## 12. Execute the complete 1,720-point suite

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
  --long-output run/paper-suite.records.jsonl
```

`--max-runs N` performs a bounded resumable segment. Repeating the command
continues from the checkpoint until all 1,720 points are complete.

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

## 14. Single-command acquisition-to-export workflow

The 28-node template declares three pinned source acquisitions, all eight
release ingestions and graphs, the 26-query/78-review gate, raw-log corpus
materialization, TransE/matcher/Qwen training, the 1,720-point suite,
five-seed aggregation, and the final hash bundle. First bind every external
workspace file and directory to its measured digest; the resulting sealed
workflow is directly executable. The runner uses argument vectors without a
shell, writes atomic state, verifies each artifact before marking the stage
complete, and resumes from the first pending node.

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
