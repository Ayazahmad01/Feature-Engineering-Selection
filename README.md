<div align="center">
  <img src="docs/project-cover.svg" alt="Feature Engineering &amp; Selection project cover" width="100%">
</div>

# Feature Engineering & Selection

**Data science lab 10 | Building and selecting candidate features**

A Python exercise demonstrating transformations, categorical encoding and three approaches to feature selection on a tabular study dataset.

## Lab coverage

| Task | Technique |
| --- | --- |
| 1 | Logarithmic transformation with `numpy.log1p` |
| 2–3 | Label encoding and department one-hot encoding |
| 4–5 | Feature interaction and degree-two polynomial features |
| 6 | Chi-square scores and top-three feature selection |
| 7 | Recursive Feature Elimination with logistic regression |
| 8 | LASSO coefficient-based selection |

## Workflow

```mermaid
flowchart TD
    A[Input workbook] --> B[Transform and encode features]
    B --> C[Build feature matrix and target]
    C --> D[Chi-square selection]
    C --> E[Standard scaling]
    E --> F[RFE with logistic regression]
    E --> G[LASSO coefficients]
```

## Repository contents

- [Lab10_Feature_Engineering_Selection.py](Lab10_Feature_Engineering_Selection.py) — the eight lab tasks.
- `Feature_Engineering_Dataset_100Rows.xlsx` — workbook expected by the script.
- Existing task image files — preserved coursework artifacts; not refreshed by this documentation update.

## Run locally

In the repository directory, use a Python 3 environment and keep the expected workbook beside the script.

```bash
python -m pip install pandas numpy scikit-learn openpyxl
python Lab10_Feature_Engineering_Selection.py
```

The script prints transformation examples, feature rankings, selected features and LASSO coefficients. Use only authorized data for educational analysis.

## Scope and verification

The script demonstrates selection methods by fitting to the supplied data. It does not train and validate an independent predictive system or establish improved model accuracy. For a predictive experiment, fit transformations, scaling and feature selection on training folds only, then evaluate on held-out data.

This documentation is based on source inspection; the script was not re-executed and no new benchmark or test result is claimed.

## Author

[Ayaz Ahmad](https://github.com/Ayazahmad01)
