---
name: split
description: Link passengers with shared tickets or matching family surnames and family
  size.
config:
  strategy: stratified_group_kfold
  group_keys:
  - Ticket
  - Family
---
# Split skill

## Instructions
Link passengers with shared tickets or matching family surnames and family size. Assign whole connected groups to a fixed stratified holdout fold. Keep holdout labels sealed until the evaluator receives a locked model. Use only development rows for EDA and model selection.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
