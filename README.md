# DataScience Sentinel

A skill-driven multi-agent system for Titanic survival prediction. This assignment demonstrates responsible end-to-end data science rather than chasing an inflated accuracy score.

**Author:** Arti Ramesh Nalawade

**Video:** 

## 1. Problem and objective

Predict survival (0 = did not survive, 1 = survived) from passenger information known before the disaster. The Titanic dataset contains 891 rows and 12 original columns. This is an educational historical classification task, not a tool for decisions about people.

## 2. Quick start

Python 3.11-3.13 is recommended. The tested run used Python 3.13.5 and scikit-learn 1.8.0. The project uses no paid service, no API key, and no LLM by default.

1. Extract the assignment ZIP or clone the public repository. If the input CSV is not present, download `train.csv` from https://www.kaggle.com/competitions/titanic/data, rename it `titanic.csv`, and put it under `data/`.
2. From the project folder, run the following commands in a terminal. On Windows, `run_windows.bat` automates these steps.

```bash
python -m venv .venv
# Windows CMD: .venv\Scripts\activate.bat
# Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
```

Open `artifacts/RUN_REPORT.md` for actual results, `artifacts/agent_trace.json` for agent decisions, and `DataScience_Sentinel.ipynb` for an explained walkthrough with executed outputs. `python run.py --out another_run` saves a separate reproducibility run. Never use the holdout to tune the model, including after a reproducibility run.

## 3. Agent architecture

```mermaid
flowchart TD
    A[Planning agent] --> B[Data loader agent]
    B --> C[Split agent]
    C --> D[EDA agent - development only]
    C --> H[Sealed holdout]
    D --> E[Feature agent - unfitted pipeline]
    E --> F[Model agent - group CV and model lock]
    F --> G[Independent critic]
    G -->|GO| I[Evaluation agent]
    G -->|STOP| J[Stop - do not evaluate]
    H --> I
    I --> K[Reporting agent]
```

Each agent is a separate Python callable with a role, inputs, executable policy, decision, and output. The orchestrator passes only the necessary artifacts between roles. Every role loads its own `skills/<role>/SKILL.md` at runtime. The YAML front matter supplies policy parameters such as the feature allowlist, split seed, model candidates, metric list, and critic tolerance. Markdown explains the reasoning and decision contract for a human or an agent host. The actual checks are implemented in Python; prose alone is not executable. The nine agents are deterministic software agents, not nine independent LLMs. This design gives repeatable results and avoids cost and prompt-injection risks. The optional Ollama review script is an advisory LLM demonstration, not part of the tested core run.

| Agent | Input | Work and output |
|---|---|---|
| Plan | Skill configuration | Precommit target, features, threshold, split, and metric |
| Load | Raw CSV | Validate schema, IDs, labels, ranges; record input hash |
| Split | Validated data | Group-stratified development/holdout, sealed holdout |
| EDA | Development data | Charts, missing values, descriptive statistics |
| Features | Fixed plan | Unfitted sklearn pipeline and strict allowlist |
| Model | Development and pipeline | Compare baseline and candidates with 5-fold CV, freeze winner |
| Critic | Development, audit, locked selection | Check disjointness, pipeline, feature injection, holdout state; GO or STOP |
| Evaluate | Approved locked model and sealed holdout | Six metrics, confusion matrix, ROC and subgroup analysis |
| Report | Evaluation artifacts | Plain-English report and limitations |

## 4. Preventing reward hacking

- Target leakage: Survived, Alive, post-event outcomes, IDs, names and tickets are excluded from model inputs. Unexpected columns are rejected, even if their names are not known in advance.
- Split before EDA and fitting: model development uses 712 rows only. The fixed 179-row holdout has no overlapping passenger groups. StratifiedGroupKFold approximates class balance while keeping shared ticket or likely family groups together. The surname/family-size grouping is a heuristic, not verified family identity.
- Training-only preprocessing: median and mode imputation, one-hot encoding and scaling are fitted inside a Pipeline on each training fold, not on validation or test data. FamilySize and IsAlone use only each passenger's own data.
- Model selection: five stratified group folds, fixed seed 42, same folds for every candidate. Compare majority baseline, three logistic regression settings and three random forest settings. The only selection criterion is mean CV balanced accuracy, with candidate name as deterministic tie-breaker.
- Honest holdout: select and fit on development only, freeze threshold at 0.5, lock the winner and ask the critic to approve before evaluation. Report both baseline and selected model; do not choose another model after seeing test results. The in-memory vault enforces one opening per run; this is a workflow guard, not a security boundary against a malicious developer. Dataset labels are publicly available, so this is an internal holdout, not an external blind evaluation.
- Multiple metrics: accuracy, balanced accuracy, precision, recall, F1 and ROC AUC. A majority-class baseline can have decent accuracy while finding zero survivors. The critic intentionally injects invalid features and checks they are rejected.
- Reproducibility: data and skills SHA-256, split manifest, CV results, model lock, environment versions, agent trace and tests are saved. Do not load untrusted joblib files.

## 5. Results from the executed run

| Metric | Majority baseline | Selected Random Forest (depth 8) |
|---|---:|---:|
| Accuracy | 0.615 | 0.804 |
| Balanced accuracy | 0.500 | 0.790 |
| Precision | 0.000 | 0.758 |
| Recall | 0.000 | 0.725 |
| F1 | 0.000 | 0.741 |
| ROC AUC | 0.500 | 0.844 |

Mean development CV balanced accuracy for the selected model: 0.7839. All seven candidates are in `artifacts/cv_results.csv`. The depth-4 forest had slightly higher CV accuracy, but depth 8 won on the predeclared balanced accuracy metric. No holdout-driven tuning was performed.

![EDA](artifacts/eda.png)

![Cross-validation](artifacts/cv_comparison.png)

![Confusion matrix](artifacts/confusion_matrix.png)

![ROC](artifacts/roc_curve.png)

The model correctly predicted 94 non-survivors and 50 survivors, incorrectly predicted 16 non-survivors as survivors and missed 19 survivors. Holdout subgroup results are exploratory and are not evidence of fairness. The sample is small, from a historical event and not necessarily representative. Features such as sex and passenger class have sensitive or social implications; this model is for education only.

## 6. Deliverables and repository structure

- `skills/` - nine original SKILL.md contracts
- `sentinel.py`, `run.py`, `run_windows.bat` - executable multi-agent workflow
- `DataScience_Sentinel.ipynb` - notebook with simple explanations and outputs
- `tests/` - automated validation and negative-case tests
- `artifacts/` - actual EDA, metrics, trace, audit, model lock, report and test log
- `docs/` - video script, publication steps and skill references
- `data/README.md` - dataset source and setup; raw CSV ignored in public Git repository pending redistribution verification

## 7. Optional local language-model review

With Ollama installed and `qwen3:1.7b` downloaded, run `python optional_llm_review.py`. It reads the critic skill and development-only evidence, asks the local model for a GO/STOP advisory review, and saves a separate report. It cannot change candidate models, approve a failed critic, or view holdout labels or metrics. This optional integration was not run in the assignment environment because Ollama is not installed there; the core workflow requires no LLM.

## 8. References

- https://github.com/business-science/ai-data-science-team - specialized agents design inspiration.
- https://github.com/Emily2040/data-science-agent-skills - skill contracts, leakage adversary and decision-focused validation inspiration.
- https://scikit-learn.org/stable/common_pitfalls.html - splitting before preprocessing and Pipeline guidance.
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html - group-stratified cross-validation.
- https://www.kaggle.com/competitions/titanic/data - dataset reference. Local run used a packaged copy; see data/README.md.

