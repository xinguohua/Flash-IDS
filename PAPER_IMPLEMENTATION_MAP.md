# AttackWeaver paper-to-artifact map

This document is the authoritative crosswalk from the immutable manuscript to
the official first-party implementation. Each row identifies the executable
module, fixed configuration, command surface, verification test, and emitted
artifact.

## Method design

| Manuscript item | Implementation | Configuration | Command | Verification | Emitted artifact |
|---|---|---|---|---|---|
| Fixed-release adapters for DARPA CDM18/CDM20, ATLAS, and OpTC | `attackweaver/datasets.py`, `attackweaver/release_ingest.py`, `attackweaver/ingest.py` | `configs/public_datasets.json`, `configs/dataset_releases.json` | `attackweaver fetch-public-data`, `attackweaver ingest-release` | `tests/test_datasets.py`, `tests/test_release_ingest.py`, `tests/test_ingest.py` | exact source snapshot + sliced normalized event JSONL + source/config/slice manifest |
| Directed typed provenance graph | `attackweaver/graph.py` | `configs/paper.json:graph_construction` | `attackweaver build-graph` | `tests/test_graph.py`, `tests/test_cli.py` | canonical graph JSON + SHA-256 manifest |
| Exact parallel-edge merge | `attackweaver/graph.py` | same head/relation/tail contract | `attackweaver build-graph` | `tests/test_graph.py` | canonical edge count and event identity |
| Functional-node and structural simplification | `attackweaver/simplification.py` | `configs/simplification.json` | `attackweaver hunt --simplification-config ...` | `tests/test_simplification.py` | simplified graph + transformation manifest |
| Process-lineage weight `W_pp` | `attackweaver/partition.py:process_process_weight` | `base_weight=1.0` | used by `attackweaver hunt` | `tests/test_partition.py` | weighted projection edge |
| Process-resource weight `W_pr` | `attackweaver/partition.py:process_resource_weight` | `base_weight=1.0` | used by `attackweaver hunt` | `tests/test_partition.py` | weighted projection edge |
| Leiden community partition | `attackweaver/partition.py:partition_graph` | `gamma=1.0`, seed 2026 | `attackweaver hunt` | `tests/test_partition.py`, `tests/test_hunt.py` | complete disjoint community membership |
| TransE initialization | `attackweaver/embedding.py` | `configs/paper.json:embedding` | `attackweaver train-transe` | `tests/test_embedding.py`, `tests/test_cli.py` | checkpoint + fit-scope/config/source hashes |
| Five-layer type-aligned graph encoder | `attackweaver/matching.py` | 32-d node, 16-d edge, five layers | `attackweaver train-matcher` | `tests/test_matching.py`, `tests/test_training.py` | matcher state and logits |
| Query-provenance cross-graph propagation | `attackweaver/matching.py` | shared matcher configuration | `attackweaver train-matcher` | `tests/test_matching.py` | aligned node representations |
| Learned provenance-edge selection | `attackweaver/matching.py` | relaxed Bernoulli temperature 0.5 | `attackweaver train-matcher` | `tests/test_matching.py`, `tests/test_pipeline.py` | edge-retention probabilities |
| Hoyer evidence compactness | `attackweaver/matching.py` | `lambda=0.3` | `attackweaver train-matcher` | `tests/test_matching.py` | joint match/compactness loss |
| Evidence-graph re-matching | `attackweaver/matching.py` | `T=0.4` | `attackweaver hunt` | `tests/test_matching.py`, `tests/test_hunt.py` | graph probability + selected evidence |
| GNN optimization | `attackweaver/training.py`, `attackweaver/pair_training.py` | Adam, `1e-4`, batch 20, 500,000 steps | `attackweaver train-matcher` | `tests/test_training.py`, `tests/test_pair_training.py` | model/optimizer/RNG/sampler checkpoint |
| Query extraction from reports | `attackweaver/report_extractor.py` | `configs/report_extractor.json` | `attackweaver extract-query` | `tests/test_report_extractor.py`, `tests/test_cli.py` | span-grounded extraction artifact |
| Three independent review consensus | `attackweaver/query.py` | three distinct reviewer identities and digests | `attackweaver finalize-query`, `attackweaver verify-query` | `tests/test_query_pairs.py` | signed query-graph artifact |
| Complete 26-scenario query-review bundle | `attackweaver/query_bundle.py`, `schemas/query_review_bundle.schema.json` | exact scenario registry order; 26 query artifacts; 78 unique review digests | `attackweaver verify-query-bundle` | `tests/test_query_bundle.py` | canonical bundle verification receipt |
| Benign graph-pair generation | `attackweaver/pairs.py` | `configs/bfs_query.json`, `configs/bfs_candidate.json`, `configs/vf2_label.json` | `attackweaver build-benign-pair` | `tests/test_query_pairs.py` | typed, directed, VF2-labeled pair |
| Report-derived graph-pair generation | `attackweaver/pairs.py` | `configs/report_pair_label.json` | `attackweaver build-report-pair` | `tests/test_query_pairs.py` | review-bound positive/negative pair |
| Chronological 8:1:1 split | `attackweaver/pair_training.py`, `attackweaver/splits.py` | earlier benign windows; later report windows | `attackweaver make-chronological-pair-split` | `tests/test_pair_training.py`, `tests/test_splits.py` | pair-split manifest |
| Matcher-to-reason handoff | `attackweaver/pipeline.py` | canonical edge/event alignment | `attackweaver hunt` | `tests/test_pipeline.py`, `tests/test_hunt.py` | grounded reasoning inputs |
| Global top-`K` step selection | `attackweaver/reasoning.py`, `attackweaver/prompts.py` | `K=7` | `attackweaver hunt` | `tests/test_reasoning.py` | validated selected candidate IDs |
| Bidirectional temporal traversal | `attackweaver/reasoning.py` | monotone time, `D=6` | `attackweaver hunt` | `tests/test_reasoning.py` | observed-edge attack paths |
| Collective path coverage termination | `attackweaver/reasoning.py` | strict JSON coverage contract | `attackweaver hunt` | `tests/test_reasoning.py` | covered/missing steps and termination |
| Deterministic 3,915-record instruction construction | `attackweaver/corpus.py`, `attackweaver/lora.py` | seed 2025; exact 2,788/1,127 counts | `attackweaver build-corpus`, `attackweaver validate-corpus` | `tests/test_corpus.py`, `tests/test_lora.py` | scaffold corpus, record provenance, 1,468 mappings, manifest |
| Raw-log-grounded instruction materialization | `attackweaver/corpus_v2.py` | raw snapshot/file/window/record + normalized event + canonical edge/path + report span + 26-scenario exclusion | `attackweaver materialize-corpus-v2`, `attackweaver validate-corpus-v2` | `tests/test_corpus_v2.py` | 3,915-record paper corpus, full evidence provenance, manifest, SHA sidecar |
| Qwen2.5-14B LoRA | `attackweaver/lora_training.py` | `configs/lora_qwen2.5-14b.json` | `attackweaver train-lora` | `tests/test_lora_training.py` | adapter + tokenizer + signed training manifest |
| Local grounded inference | `attackweaver/local_backend.py` | pinned Qwen revision + adapter | `attackweaver hunt --backend local` | `tests/test_local_backend.py` | paths, usage, timing, resources |
| GPT-4o comparison inference | `attackweaver/backends.py` | `configs/gpt4o_2024-11-20.json` | `attackweaver hunt --backend openai` | `tests/test_reasoning.py`, `tests/test_hunt.py` | paths, exact usage, estimated API cost |
| Single-command full reproduction DAG | `attackweaver/reproduction_workflow.py`, `attackweaver/paper_seed_training.py` | `configs/reproduction_workflow.template.json`, `schemas/reproduction_workflow.schema.json` | `attackweaver bind-reproduction-workflow`, `attackweaver reproduce-paper` | `tests/test_reproduction_workflow.py`, `tests/test_paper_seed_training.py` | real-input-bound 29-node workflow, independent five-seed model bundle, hash-sealed per-stage state, complete export |

## Evaluation setup and assets

| Manuscript item | Implementation / asset | Command | Verification |
|---|---|---|---|
| DARPA E3/E5, OpTC, ATLAS acquisition | `configs/public_datasets.json`, `attackweaver/datasets.py` | `attackweaver fetch-public-data` | `tests/test_datasets.py` |
| Eight native release views | `configs/dataset_releases.json`, `attackweaver/release_ingest.py` | `attackweaver ingest-release` | `tests/test_release_ingest.py` |
| 26 evaluation scenarios | `configs/paper_scenarios.json`, `attackweaver/scenario_registry.py` | `attackweaver validate-scenarios` | `tests/test_scenario_registry.py` |
| Attack-node annotations | 51 source files, 50 evaluation-ready files, 6,221 unique node references in `data/ground_truth/orthrus/` and `data/ground_truth/catalog/` | `attackweaver catalog-ground-truth`, `attackweaver materialize-ground-truth` | `tests/test_ground_truth.py` |
| Scenario prediction scoring | `attackweaver/scenario_evaluation.py` | `attackweaver evaluate-scenario` | `tests/test_scenario_evaluation.py`, `tests/test_cli.py` |
| Five-run protocol | `attackweaver/experiments.py` | `attackweaver aggregate-scenarios`, `attackweaver summarize-runs` | `tests/test_experiments.py`, `tests/test_cli.py` |
| Graph metrics | `attackweaver/metrics.py` | evaluation commands | `tests/test_metrics.py` |
| Community F1 | `attackweaver/metrics.py:community_f1` | evaluation commands | `tests/test_metrics.py` |
| Coverage, Precision, FPR, WR | `attackweaver/metrics.py:node_metrics` | evaluation commands | `tests/test_metrics.py`, `tests/test_scenario_evaluation.py` |
| Partition/search/reconstruction time and memory | `attackweaver/resource_monitor.py`, `attackweaver/hunt.py` | `attackweaver hunt` | `tests/test_resource_monitor.py`, `tests/test_hunt.py` |
| Host RSS, CUDA allocated/reserved, and `nvidia-smi` used memory | `attackweaver/resource_monitor.py` | `attackweaver hunt --host-memory-policy required --gpu-memory-policy required --nvidia-smi-policy required` | `tests/test_resource_monitor.py`, `tests/test_hunt.py` |
| Complete 2,220-point plan | `attackweaver/paper_suite.py` | `attackweaver plan-paper-suite` | `tests/test_paper_suite.py` |
| Resumable complete-suite execution | `attackweaver/paper_suite_runner.py` | `attackweaver run-paper-suite` | `tests/test_paper_suite_runner.py` |
| Structured manuscript reference layer | `results/reported/` | manifest verification | `tests/test_reported_results.py` |
| Eight-dataset RQ4 figure atlas | `scripts/build_rq4_by_dataset_profiles.py`, `scripts/plot_rq4_by_dataset_profiles.py`, `website/hyperparameters.html` | exact E3-Trace series plus explicitly normalized operating-point companions | `tests/test_reported_results.py` |

## Research questions

| RQ | Paper question | Complete implementation path | Fixed points / outputs |
|---|---|---|---|
| RQ1 | Threat-matching effectiveness | `baselines.py`, `baseline_training.py`, `baseline_inference.py`, pair split, scenario evaluator, five-run aggregator | AttackWeaver plus Poirot, DeepHunter, ProvG-Searcher, APT-CGLP, IsoNet++; Accuracy/F1/Precision/Recall/FPR |
| RQ2 | Evidence interpretability | `explainers.py`, `ablations.py` | AttackWeaver score, GNNExplainer, PGExplainer, CGIB; five-run edge ROC-AUC |
| RQ3 | Core-component impact | `ablations.py`, `ablation_runtime.py`, `experiment_runner.py`, `configs/ablations.json` | full system plus ten single-factor variants; CF1/Precision/Recall/Coverage/WR |
| RQ4 | Parameter influence | `experiment_runner.py`, `experiments.py`, `configs/evaluation.json` | 5 values each for gamma, lambda, T, D, K across eight release views; 1,000 five-seed points |
| RQ5 | Performance overhead | `hunt.py`, `resource_monitor.py`, `experiments.py` | partition/search/reconstruction time; host/CUDA peak memory; five-run mean |
| RQ6 | LLM effectiveness and practicality | `local_backend.py`, `backends.py`, `scenario_evaluation.py` | Qwen2.5-14B LoRA and GPT-4o-2024-11-20; quality, calls, tokens, latency, cost |
| RQ7 | Adversarial robustness | `perturbations.py`, scenario evaluator | real benign-edge camouflage and real IOC-edge dilution at 30% and 50% |

## Integrity rules

All durable artifacts use canonical JSON and SHA-256 identities. Training
checkpoints bind upstream data, split, configuration, model/optimizer state,
absolute step, and random-number-generator state. Scenario outputs bind the
ground truth, dataset, hunt configuration, checkpoints, resource measurements,
and perturbation. Five-run summaries accept exactly seeds 2026–2030 and use
sample standard deviation for effectiveness metrics.

`attackweaver plan-paper-suite` binds the immutable manuscript digest and 17
fixed configuration/result-manifest inputs to 2,220 deterministic run IDs.
`attackweaver run-paper-suite` verifies those identities before each external
evaluation and checkpoints atomically. `attackweaver reproduce-paper` extends
the same principle across acquisition, ingestion, graph construction, the
three-review gate, corpus materialization, training, RQ execution,
aggregation, and export.
