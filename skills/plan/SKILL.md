---
name: plan
description: Define the prediction time, metric, features and evaluation plan before
  examining outcomes.
config:
  target: Survived
  seed: 42
  primary_metric: balanced_accuracy
  holdout_folds: 5
  cv_folds: 5
  threshold: 0.5
  numeric:
  - Age
  - SibSp
  - Parch
  - Fare
  - FamilySize
  - IsAlone
  categorical:
  - Pclass
  - Sex
  - Embarked
  forbidden:
  - Survived
  - Alive
  - PassengerId
  - Name
  - Ticket
  - Cabin
  - Boat
  - Body
  - Home.dest
---
# Plan skill

## Instructions
Define the prediction time, metric, features and evaluation plan before examining outcomes. Only use information available before the disaster. Do not change the plan after opening the holdout.

## Decision contract
Record problem, inputs, checks, findings, decision (GO or STOP), risks, next actions and artifacts. Stop on a failed required check. Never invent results or modify a metric to improve a score.
