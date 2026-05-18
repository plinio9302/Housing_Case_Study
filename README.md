# Housing Price Prediction — Ames Dataset

**Author:** Plinio Durango, Selina Katumba, Grace Tran
**Course:** Machine Learning Case Study
**Tools:** Python, scikit-learn, statsmodels, pandas, matplotlib, seaborn

## Overview

This project applies regularized regression techniques to predict residential housing sale prices using the Ames Housing dataset. The analysis covers the full ML pipeline: data loading, exploratory data analysis, feature engineering, multicollinearity diagnostics, model training, hyperparameter tuning, and comparative evaluation.

## Dataset

| Property | Value |
|----------|-------|
| Source | Ames Housing Dataset (housing.txt) |
| Target | `SalePrice` (continuous) |
| Features | 80+ variables (structural, neighborhood, condition, utilities) |

## Pipeline

| Step | Description |
|------|-------------|
| 1. Data Loading | Load Ames dataset with proper NA handling |
| 2. EDA | Distribution of SalePrice, missing values, correlations |
| 3. Feature Engineering | Encoding categoricals, handling nulls, derived features |
| 4. Multicollinearity | Variance Inflation Factor (VIF) analysis via statsmodels |
| 5. Preprocessing | StandardScaler normalization, train/test split |
| 6. Baseline Model | Ordinary Least Squares (OLS) Linear Regression |
| 7. Ridge Regression | L2 regularization to handle multicollinearity |
| 8. Lasso / LassoCV | L1 regularization for automatic feature selection |
| 9. Model Comparison | R², MSE, cross-validation scores across all models |

## Models

- **Linear Regression** — baseline OLS model
- **Ridge Regression** — penalizes large coefficients (L2), retains all features
- **Lasso Regression** — drives irrelevant coefficients to zero (L1), built-in feature selection
- **LassoCV** — cross-validated to automatically select the optimal regularization alpha

## Key Concepts

- **VIF Analysis** — detecting and resolving multicollinearity before modeling
- **Regularization** — Ridge vs. Lasso tradeoffs in high-dimensional housing data
- **Cross-Validation** — robust model selection via k-fold CV
- **Feature Importance** — interpreting Lasso coefficients to identify the most influential housing attributes

## Repository Structure

```
Housing_Case_Study/
├── Housing_Case_Study.ipynb    # Full ML pipeline notebook
├── House_Price_Case_Study.pdf  # Case study reference PDF
├── housing.txt                 # Ames Housing dataset
└── README.md
```

## How to Run

```bash
git clone https://github.com/plinio9302/Housing_Case_Study.git
cd Housing_Case_Study
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
jupyter notebook Housing_Case_Study.ipynb
```

## Technologies

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![statsmodels](https://img.shields.io/badge/statsmodels-Statistics-green)

## References

- Ames Housing Dataset — De Cock (2011): http://jse.amstat.org/v19n3/decock.pdf
- scikit-learn Documentation: https://scikit-learn.org
- statsmodels Documentation: https://www.statsmodels.org
