# Reproduction status

This repository is being rebuilt as a **paper-derived reference
implementation** of the current TDSC AttackWeaver manuscript. It is not a
bit-for-bit release of the authors' experimental artifact.

## What the paper specifies

- process-resource collaboration weights followed by Leiden partitioning with
  resolution `gamma = 1.0`;
- TransE initial entity/relation representations;
- a five-layer, type-aligned cross-graph encoder with 32-dimensional node
  states and 16-dimensional edge states;
- a learned provenance-edge selector, relaxed Bernoulli sampling during
  training, Hoyer effective-support compactness, and joint matching loss with
  `lambda = 0.3`;
- soft probability-weighted evidence graphs at inference and a match threshold
  of `T = 0.4`;
- grounded, bidirectional provenance traversal with one global top-`K`
  selection per round (`K = 7`) and `D_max = 6`;
- Qwen2.5-14B LoRA fine-tuning with rank 8, learning rate `1e-4`, and five
  epochs on 3,915 instruction samples.

## What is unavailable

The public checkout does not contain the final 3,915-sample instruction corpus,
the report-derived graph-pair annotations and manual verification records, the
final paper-aligned checkpoints, the five raw experimental runs, or the exact
prompt set used to produce the paper's
numbers. Several implementation choices are also unspecified in the manuscript,
including TransE training hyperparameters, the numerical value of
`W_base`, the Leiden random seed, the TransE fit scope and out-of-vocabulary
policy for later report-derived graphs, the relaxed-Bernoulli temperature
schedule, the exact Qwen checkpoint and LoRA target modules, BFS subgraph
sizes, temporal tie handling, the
functional-node equivalence attributes, the non-essential/maintenance pruning
lists, the Graph Isomorphism Hashing scope and collision policy, and the exact
query-extractor version/configuration.

Those choices are exposed as configuration rather than silently invented. The
included synthetic tests validate equations, shapes, grounding invariants, and
end-to-end control flow; they do **not** reproduce the reported accuracy.

## Legacy code

The original `process/` directory is retained temporarily for traceability. It
implements an older GMN/GNNExplainer pipeline and must not be cited as the
current evidence-selector method. New, paper-aligned code lives in the
`attackweaver/` package.
