# How much do scaling techniques change the performance of machine learning models?

Real datasets mix features with very different ranges, and many models are confused by that. This project compares **13 scaling techniques** with **3 models** (SVM, KNN and XGBoost) on **4 public datasets**, using 10-fold cross-validation.

It is a course research paper (AI342 Advanced Data Science, Misr University for Science and Technology), written by Ibrahim Gamal. It has not been published in a journal. [Read the paper (PDF)](paper/scaling-techniques-paper.pdf).

## Main findings

- **SVM and KNN need scaling.** It improved accuracy in 88 of their 104 cases.
- **SVM gains the most.** With the best technique for each dataset, accuracy rose by 9.98 points on average, and from 49.9% to 76.4% on the Students' Dropout dataset.
- **XGBoost barely changes,** as expected from a model built on decision trees.
- **Scale the columns, not the rows.** Across all cases, average accuracy was 87.6% for columns only, 86.7% for both and 81.7% for rows only.

![Accuracy change for every technique, model and dataset](Results/figures/fig_delta_vs_baseline.png)

| Dataset | SVM: no scaling → best | KNN: no scaling → best |
| --- | --- | --- |
| Breast Cancer (WDBC) | 91.56% → 97.54% | 93.50% → 97.01% |
| Hepatitis C (HCV) | 94.96% → 96.59% | 94.32% → 95.12% |
| Raisin | 81.78% → 87.67% | 82.78% → 86.00% |
| Students' Dropout | 49.93% → 76.36% | 60.56% → 69.87% |

"Best" is the highest of the 13 techniques on the same cross-validation folds, so it is slightly optimistic.

## How it works

- **No data leakage:** scaling factors and missing-value medians are learned from the training folds only, inside a scikit-learn pipeline.
- **Custom scaler:** [`scaling_techniques.py`](Code/scaling_techniques.py) implements equilibration, arithmetic and geometric mean, de Buchet, IBM MPSX, Lp-norm, normalization and Z-score as one scikit-learn transformer.
- **Statistics:** Friedman and Wilcoxon tests compare the techniques.

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
cd Code
python experiment.py main        # 1,680 model fits, about 2 minutes on 4 cores
python experiment.py extension   # rows, columns or both, about 3 minutes
python experiment.py tuned       # SVM grid search on WDBC, about 5 minutes
python analysis.py               # tables, statistics and figures
```

Results are written to `Results/`.

## Reproducibility

The files in `Results/` come from a re-run in December 2026 with Python 3.13, scikit-learn 1.10.0 and XGBoost 3.5.0. The SVM and KNN results (Tables 3 and 4) and the grid search accuracies (Table 5) match the paper. XGBoost gives slightly different numbers on Students' Dropout, so the re-run counts 94 improved cases out of 156, where the paper reports 99. "No scaling" also ranks second worst instead of worst.

## Data

All four datasets come from the UCI Machine Learning Repository: Breast Cancer Wisconsin (Diagnostic), HCV data, Raisin, and Predict Students' Dropout and Academic Success. Full references are in the paper.
