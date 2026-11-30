# Experiment 1: Split MNIST — design review

Status: interview in progress; implementation has not been approved.

The user's experiment brief is the primary source of truth. This document
records requirements and open decisions; recommendations are not accepted
decisions. No training, pilots, dataset downloads, or experimental results
are authorized during implementation.

## Fixed requirements

- Research question: relate internal representation changes and neuron
  activation to stability, plasticity, and naturally emerging functional
  specialization during sequential learning.
- Five binary tasks: (0,1), (2,3), (4,5), (6,7), (8,9).
- Task-incremental protocol with known task identity at inference.
- Shared MLP: three hidden layers of 512 ReLU neurons; one two-class head
  per task. Freeze a head after its task completes; continue updating the
  shared feature extractor.
- SGD: learning rate 0.01, momentum 0.9; reset momentum at task transitions.
- No replay, explicit routers, or forgetting-mitigation methods.
- Checkpoints before/after every task and at 25%, 50%, and 75% progress.
- Canonical, relatively high-similarity, and low-similarity orders, defined
  by a documented frozen-encoder feature-similarity procedure.
- Five predetermined seeds; configurable hyperparameters; consistent
  training budgets; fixed balanced probes excluded from training.
- Test accuracy/loss, accuracy matrices, completion-relative forgetting,
  average forgetting/accuracy/incremental accuracy, backward transfer,
  and retention trajectories.
- Acquisition curves and normalized AUC; matched fresh-model baselines;
  continual-minus-fresh AUC and final-accuracy comparisons.
- Layer representations on identical probe inputs; linear CKA and drift
  between checkpoints and relative to task completion.
- Neuron mean activation/frequency, layer sparsity, task selectivity,
  associated sets, Jaccard overlaps, longitudinal changes, and shuffled
  task-label controls.
- Temporary layer-specific inference ablations; probe-selected neurons;
  held-out test evaluation; multiple fractions and repeated, equally sized
  random controls matched for layer and typical activation magnitude.
- Associations across measurements, seed-level summaries and individual
  runs, and the requested learning/internal-dynamics/intervention figures.
- Persist configurations, structured measurements, checkpoints, provenance,
  and metadata. Validate metrics, isolation, frozen heads, checkpointing,
  and ablation behavior without executing experiments during development.
- Notebook-based PyTorch implementation inside this directory, with local
  single-seed pilot and full five-seed instructions for later user execution.
- Neuron-level parameter displacement across checkpoints,
  measured through changes in incoming weight vectors.
- Neuron-level gradient magnitudes accumulated during training,
  before optimizer updates, to characterize the distribution
  of learning signals across shared hidden layers.
- Associations between neuronal activation, task selectivity,
  gradient magnitude, parameter displacement, task similarity,
  representation drift, acquisition, and forgetting.
- Investigate naturally emerging patterns of functional and
  update specialization without assuming the existence of
  an explicit or autonomous routing mechanism.

## Decision tree

Round 1 frontier (all pending):

1. Evidence policy: input-group specialization versus claims about routing;
   inferential unit and limitations of five seeds.
2. Notebook architecture: authoritative implementation notebooks and paired
   importable modules versus entirely notebook-contained execution.
3. Similarity reference: auxiliary jointly trained reference encoder versus
   a fixed randomly initialized encoder or an external supplied checkpoint.
4. Data isolation policy: global split/probe manifests; separate selection
   and confirmation probes; prohibit test-driven design choices.
5. Training budget: equal optimizer updates versus equal dataset passes.
6. Selectivity semantics: continuous, nonexclusive task association versus
   exclusive neuron assignment.
7. Longitudinal intervention: preserve task-completion neuron identities
   versus reselect at every checkpoint, or support both explicitly.
8. Compute allocation: all-checkpoint observation versus boundary-focused
   default interventions with configurable denser analysis.

Downstream decisions to resolve after their prerequisites:

- Exact partition sizes, indices, seeds, reference-encoder fitting budget,
  transforms, similarity estimator, permutation-order objective, tie rules,
  and task-position confounding.
- Exact step schedule, batch size, fresh-model pairing and reuse, head
  initialization, checkpoint event identities, and exact resume semantics.
- Selectivity equation, inactivity handling, set sizes, permutation null,
  multiplicity, independent confirmation, and overlap edge cases.
- Ablation fractions, reference/current masks, activation-matching metric,
  matching tolerances/fallbacks, control repetitions, and contrast signs.
- CKA estimators, task/global probe views, zero-variance handling, cache
  strategy, storage estimates, association summaries, and figure schemas.
- Notebook/module synchronization, configuration/result schemas,
  validation boundary, dependency setup, and local execution commands.

The detailed implementation plan will follow these decisions and require
explicit design approval before implementation begins.

## Methodological references checked

- Kornblith et al., *Similarity of Neural Network Representations Revisited*:
  <https://proceedings.mlr.press/v97/kornblith19a.html>.
  Linear CKA is the required representation-comparison method. Comparing
  different task distributions for ordering requires its own separately
  specified estimator; arbitrary pairing of different-task examples will
  not be treated as matched observations for CKA.
- De Lange et al., *Continual evaluation for lifelong learning: Identifying
  the stability gap*: <https://arxiv.org/abs/2205.13452>.
  Sparse checkpoints can miss transient forgetting; the required quarterly
  measurements must not be described as locating the worst stability gap.

## Repository context

The exact existing directory name is `split-MNIST`. Historical E1 settings
do not override this experiment's requirements. Shared vocabulary and ADRs
belong at the `ml_lab` Git root under the repository's single-context policy;
neither existed when the design interview began. This file is an experiment
design record, not an alternative glossary or ADR hierarchy.
