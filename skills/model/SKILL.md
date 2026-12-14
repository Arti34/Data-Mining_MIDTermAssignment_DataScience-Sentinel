---
name: model
description: Run a majority-class baseline and predeclared candidate models on identical
  stratified group folds.
config:
  candidates:
  - dummy
  - logistic
  - random_forest
  logistic_c:
  - 0.1
  - 1.0
  - 10.0
  rf_depth:
  - 4
  - 8
  - null
  rf_estimators: 150
  metrics:
  - accuracy
  - balanced_accuracy
  - precision
  - recall
  - f1
  - roc_auc
---
# Model skill

## Instructions
Run a majority-class baseline and predeclared candidate models on identical stratified group folds. Select only by mean development CV balanced accuracy. Record all candidates and variability. Fit the winner and baseline on development data only, then freeze them.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
