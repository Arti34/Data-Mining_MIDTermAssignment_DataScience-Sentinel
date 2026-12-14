---
name: load
description: Check the file schema, unique passenger IDs, valid target labels, nonnegative
  numerical values and missingness.
config:
  required:
  - PassengerId
  - Survived
  - Pclass
  - Name
  - Sex
  - Age
  - SibSp
  - Parch
  - Ticket
  - Fare
  - Cabin
  - Embarked
---
# Load skill

## Instructions
Check the file schema, unique passenger IDs, valid target labels, nonnegative numerical values and missingness. Record source hash. Reject missing targets, invalid rows and unexpected columns rather than silently fixing them.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
