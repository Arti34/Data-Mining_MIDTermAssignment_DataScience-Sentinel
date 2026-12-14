# Run report

Development rows: 712; holdout rows: 179.

Selected on development CV balanced accuracy: `rf_depth8`. The holdout was opened once after the critic approved the workflow.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| dummy | 0.615 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |
| selected:rf_depth8 | 0.804 | 0.790 | 0.758 | 0.725 | 0.741 | 0.844 |

Confusion matrix (rows actual, columns predicted; 0 then 1): [[94, 16], [19, 50]].

## What we learned
- The baseline shows how well a simple majority-class guess works.
- Development EDA shows survival differences across passenger class and sex. These are historical associations, not causal claims.
- Group separation and fold-local preprocessing reduce leakage.
- The holdout is small; these results do not prove performance on future populations. Group definitions are imperfect and subgroup sample sizes are small. Do not use this model for real decisions about people.
- The agents use deterministic Python rules and executable skill metadata, not a language model.
