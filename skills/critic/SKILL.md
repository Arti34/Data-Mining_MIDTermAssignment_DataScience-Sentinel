---
name: critic
description: Independently check group and row disjointness, class-rate similarity,
  feature allowlist, unfitted pipeline template, identical CV splits, candidate coverage
  and holdout unopened.
config:
  max_class_rate_gap: 0.12
  require_group_disjoint: true
  require_baseline: true
  require_pipeline: true
---
# Critic skill

## Instructions
Independently check group and row disjointness, class-rate similarity, feature allowlist, unfitted pipeline template, identical CV splits, candidate coverage and holdout unopened. Run a deliberately invalid feature probe. Return GO or STOP. No model is evaluated on holdout when checks fail.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
