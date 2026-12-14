# Video walkthrough script

This is the narration used in the included MP4. The video uses generated slides with actual output charts and synthesized narration. It is an explanation of the completed run, not a live screen recording.

## DataScience Sentinel

Hello. In this demonstration, I explain Data Science Sentinel, a skill-driven multi-agent system for Titanic survival prediction. The objective is not to chase the highest score. It is to build a complete data science workflow with reliable evaluation and evidence.

## 1 / Reproduce the project

The project uses Python, pandas and scikit learn. It does not require a paid API. The user places the Titanic training CSV in the data folder, installs the dependencies, and runs run dot py. All nine agents execute in order, and the outputs are saved in artifacts. The notebook shows the same workflow with explanations.

## 2 / Skills and agents

Each specialized agent loads its own skill file. The YAML configuration supplies executable policy, and the Markdown describes the checks and decision contract. The Python orchestrator passes outputs to the next agent. These are deterministic software agents, not nine separate language models. An optional local Ollama advisory reviewer is included but was not tested here.

## 3 / Protect the holdout

The data loader validates the schema and unique passenger identifiers. Before exploratory analysis or preprocessing, the split agent separates the data into seven hundred twelve development rows and one hundred seventy nine holdout rows. Shared tickets and probable families remain in the same partition. Both sets have similar survival rates.

## 4 / Explore and prepare

The exploratory data analysis agent uses development data only. The charts show missing values, class balance and survival patterns. The feature agent creates an unfitted pipeline. Numeric imputation uses the median, and categorical imputation uses the most common value. Scaling and one hot encoding are learned only on each training fold.

## 5 / Choose the model

The modeling agent compares seven candidate configurations, including a majority class baseline. Every candidate uses the same five group stratified cross validation folds. The selection metric is balanced accuracy. The random forest with maximum depth eight wins, with mean balanced accuracy of about seventy eight point four percent. The model is then frozen.

## 6 / Independent critic

The critic is the most important safety stage. It independently checks the split, feature allowlist, pipeline, baseline, model lock and holdout status. It deliberately injects three invalid features and confirms they are rejected. All fifteen checks passed. If a required check fails, the evaluation agent cannot open the holdout.

## 7 / Honest final evaluation

After the critic approves, the evaluator opens the holdout once. The selected model achieves about eighty point four percent accuracy and seventy nine percent balanced accuracy. Its F one score is zero point seven four one and its ROC A U C is zero point eight four four. The majority baseline gets over sixty one percent accuracy but detects no survivors. This explains why multiple metrics are necessary.

## 8 / Results and testing

The reporting agent saves the full evidence, including the agent trace, model lock, confusion matrix and ROC curve. Nineteen automated tests passed, including negative tests for leakage, invalid datasets and unauthorized holdout access. The dataset is small and historical, so these results do not prove fairness or real world generalization.

## 9 / Submission

To conclude, this assignment demonstrates skill driven multi-agent data science from data loading to honest evaluation. The GitHub-ready package contains source code, skills, an executed notebook, test results and experiment artifacts. The raw data can be obtained from Kaggle using the instructions in the README. Thank you.
