---
name: evaluate
description: Open the sealed holdout once after GO and model lock.
config:
  metrics:
  - accuracy
  - balanced_accuracy
  - precision
  - recall
  - f1
  - roc_auc
  subgroups:
  - Sex
  - Pclass
---
# Evaluate skill

## Instructions
Open the sealed holdout once after GO and model lock. Score winner and predeclared baseline with the same fixed threshold. Generate confusion matrix, ROC curve and subgroup diagnostics. Report poor results without tuning, reseeding or choosing another model.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
