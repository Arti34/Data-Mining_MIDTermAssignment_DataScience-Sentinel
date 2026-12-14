---
name: features
description: Build an sklearn Pipeline with a deterministic row-wise family-size transformation,
  an explicit feature allowlist, a ColumnTransformer, numeric median imputation and
  scaling, categorical mode imputation and one-hot encoding.
config:
  imputation_numeric: median
  imputation_categorical: most_frequent
  encoding: one_hot
  scaling: standard
---
# Features skill

## Instructions
Build an sklearn Pipeline with a deterministic row-wise family-size transformation, an explicit feature allowlist, a ColumnTransformer, numeric median imputation and scaling, categorical mode imputation and one-hot encoding. Fit all learned transforms inside cross-validation.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
