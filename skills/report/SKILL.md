---
name: report
description: Summarize the exact methods, all candidate metrics, holdout metrics,
  limitations, agent decisions and artifacts.
config: {}
---
# Report skill

## Instructions
Summarize the exact methods, all candidate metrics, holdout metrics, limitations, agent decisions and artifacts. Distinguish development CV from holdout. Do not claim real-world generalization or fairness based on a small historical dataset.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
