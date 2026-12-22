# Week 04 – Evaluation and Decision Tree

## Project objective
Evaluate a Decision Tree classifier using the built-in Wine dataset. Compare model complexity, tune a small parameter grid without using the final test set, report a labeled confusion matrix and macro F1, and calculate regression metrics on a separate numeric example.

## Folder contents
- `src/decision_tree_evaluation.py` – complete Wine classification experiment and regression metric example.
- `walkthrough_reproduction/walkthrough.py` – separate small walkthrough reproduction with its own sample input.
- `walkthrough_reproduction/sample_input_description.txt` – provenance and replacement note for the walkthrough input.
- `tests/test_boundaries.py` – boundary and metric checks.
- `outputs/` – captured actual console output from the run.

## Requirements
- Python 3.9 or later
- scikit-learn
- numpy

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Run instructions
From this folder:
```bash
python src/decision_tree_evaluation.py
python walkthrough_reproduction/walkthrough.py
python tests/test_boundaries.py
```

## Data provenance
The main classification data comes from `sklearn.datasets.load_wine`, a built-in dataset distributed with scikit-learn; no external data file is downloaded. The walkthrough uses a self-created synthetic teaching dataset of 9 rows and 2 numeric features. The regression example is a self-created numeric list of 5 actual/predicted values.

## Split and evaluation strategy
The Wine data is split using stratification into 60% training, 20% development, and 20% final test data (random state 42). A StratifiedKFold with 5 folds is used on the training partition to compare max_depth values 1, 3, 5, and unrestricted (`None`) with min_samples_leaf values 1, 3, and 5. Macro F1 is the selection metric. The selected model is checked on development data, then refit on train + development and evaluated once on the held-out test partition.

Decision trees do not require feature scaling, so the pipeline uses the raw numeric features and a `DecisionTreeClassifier`.

## Why the final test set is not used for tuning
The test set is kept separate until all model choices are complete. Repeatedly checking test scores while changing depth or leaf size would leak information from the test set into model selection, making the final score optimistic and less representative of performance on unseen data.

## Key observations
1. A very shallow tree can underfit because it has too few splits to represent all class boundaries.
2. An unrestricted tree can fit training data very closely but may generalize less well; compare its training and development scores.
3. Macro F1 gives equal importance to each wine class, unlike accuracy which can be dominated by a more frequent class.

## Mistake analysis
The script prints the first held-out class mistake, if one occurs, with actual and predicted class names. The accompanying explanation describes how threshold-based splits can place a borderline sample in a neighboring class. If the chosen random split produces no mistakes, the script reports that fact rather than inventing an error.

## Regression example
The script separately reports MAE, MSE, and RMSE for a small numeric example. These regression metrics are not calculated on the Wine classification labels.

## Boundary tests
The test script checks a single-row dataset, duplicate observations, expected rejection of an empty training input, and regression calculations involving zero and negative values.

## Reproducibility
All random model and split operations use `random_state=42`. Console output is stored in `outputs/`. Re-run the commands above to reproduce it.

## Note about Sheet 3
The separate walkthrough folder is implemented as a reproducible teaching example. If the exact Sheet 3 code/input is available in your course material, replace the sample `X` and `y` in `walkthrough_reproduction/walkthrough.py` with those exact supplied values. The main Wine evaluation task is independent of that walkthrough.
