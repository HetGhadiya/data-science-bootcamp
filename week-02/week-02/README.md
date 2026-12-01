# Week 2 - Supervised Learning

Workflow in scikit-learn from train/test split to evaluation, for regression and classification, including tree ensembles.

Datasets: California Housing (regression), Iris (warm-up), Breast Cancer Wisconsin (week-end task), Titanic (preprocessing demo).

## Files
- `week2_supervised_learning.ipynb` - core tasks 1-8 and both stretch tasks
- `week2_weekend_breast_cancer.ipynb` - week-end task (four models, cross-validation, confusion matrices)
- `comparison_table.csv` - the comparison table below
- `data/` - `titanic.csv`, and `california_housing.csv` (used only if `fetch_california_housing()` cannot download)

## How to run
```
pip install -r requirements.txt
jupyter notebook
```

## What is covered
| Task | Where in the core notebook |
|---|---|
| ML workflow, stratified split, data leakage, bias-variance plot | Section 1 |
| Linear regression, residuals, MAE / MSE / RMSE / R2, polynomial, Ridge, Lasso | Section 2 |
| Logistic regression: sigmoid, decision boundary, probabilities, thresholds | Section 4 |
| KNN and decision trees (`plot_tree`, effect of `max_depth`) | Section 5 |
| Random Forest, Gradient Boosting, XGBoost, feature importance | Section 6 |
| Scalers, OneHotEncoder, ColumnTransformer, one Pipeline | Section 7 |
| Confusion matrix, precision / recall / F1, ROC-AUC, PR curve, StratifiedKFold | Section 8 |
| SHAP for one XGBoost prediction | Stretch 1 |
| Linear regression with gradient descent in NumPy | Stretch 2 |

## Week-end task: Breast Cancer Wisconsin

Each model is a `Pipeline` (StandardScaler + model). Label flipped so 1 = malignant, so a false negative (FN) is a missed cancer.
CV columns: 5-fold `StratifiedKFold` on the 455 training rows. Test columns: 114 held-out patients (42 malignant).

| Model               |   CV F1 |   CV ROC-AUC |   CV recall |   test precision |   test recall |   test F1 |   test ROC-AUC |   missed cancers (FN) |   false alarms (FP) |
|:--------------------|--------:|-------------:|------------:|-----------------:|--------------:|----------:|---------------:|----------------------:|--------------------:|
| Logistic Regression |   0.964 |        0.996 |       0.953 |            0.975 |         0.929 |     0.951 |          0.996 |                     3 |                   1 |
| Decision Tree       |   0.89  |        0.902 |       0.865 |            0.944 |         0.81  |     0.872 |          0.877 |                     8 |                   2 |
| Random Forest       |   0.946 |        0.988 |       0.935 |            1     |         0.929 |     0.963 |          0.994 |                     3 |                   0 |
| XGBoost             |   0.961 |        0.994 |       0.953 |            1     |         0.881 |     0.937 |          0.994 |                     5 |                   0 |

### Recommendation: ship Logistic Regression with a 0.3 threshold

1. Best cross-validated F1 (0.964), ROC-AUC (0.996) and recall (0.953, tied with XGBoost). Random Forest and XGBoost are within about one standard deviation, so the extra complexity does not pay off. The Decision Tree is clearly the weakest.
2. False negatives matter most. At threshold 0.5, Logistic Regression and Random Forest each miss 3 of 42 cancers on the test set, XGBoost 5, Decision Tree 8.
3. A threshold of 0.3, chosen with cross-validation on the training data only, brought Logistic Regression to 1 missed cancer with the same 1 false alarm. A false alarm means an extra test, a missed cancer can cost a life.
4. It is simple, fast and explainable (one coefficient per feature), which helps clinicians trust and check it.
5. Caveat: only 114 test patients, so a 1-2 patient difference is not conclusive. Real use needs validation on other hospitals' data, a calibration check, and monitoring of recall. It should support, not replace, a clinician.

## Summary of findings

- **Workflow:** split first (stratified) and fit every learned step inside a Pipeline on training data only. On pure noise a leaky setup scored 0.86 against an honest 0.58.
- **Bias-variance:** more complexity lowers train error but eventually raises test error (best degree 3, overfit at degree 9 in the sine example).
- **Regularisation:** Ridge shrinks coefficients, Lasso can set them to exactly 0. They rescued the degree-3 housing model (test R2 from -17.9 to 0.51 with Ridge and 0.56 with Lasso).
- **Trees vs ensembles:** a single tree memorises the training data (train 1.0, test about 0.93). Ensembles clearly beat linear regression on California Housing (XGBoost R2 0.846 vs 0.576), but are harder to explain.
- **Metrics:** for imbalanced or medical data use recall, F1, ROC-AUC and precision-recall instead of accuracy alone, validate with StratifiedKFold, and choose the threshold on training data.
