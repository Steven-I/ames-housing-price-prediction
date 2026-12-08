---

## 📌 Executive Summary

This repository presents an end-to-end Data Mining solution for real estate valuation using the **Ames Housing Dataset** (2,930 properties across 81 attributes). Structured strictly according to the **Knowledge Discovery in Databases (KDD)** framework, the project evaluates five distinct machine learning algorithms to predict residential sale prices, optimize pricing accuracy, and identify key structural drivers in real estate valuation.

---

## 🔬 KDD Methodology Breakdown

The pipeline implements every phase of the 5-step KDD process:

1. **Data Selection & Ingestion:** Ingests 2,930 instances with 81 attributes, automatically handling local file checks (`AmesHousing.csv`), remote fallback mirrors, or synthetic fallback data.
2. **Data Preprocessing:** 
   - Removes severe non-representative outliers following Dean De Cock's domain recommendations ($GrLivArea > 4000 \text{ sq ft}$ with $SalePrice < \$300,000$).
   - Imputes missing continuous attributes (e.g., `LotFrontage`) using neighborhood-specific median values rather than global means.
3. **Data Transformation:** 
   - Applies natural log transformation ($\log(1+y)$) to target `SalePrice` to correct right-skewness and stabilize residual variance.
   - One-hot encodes categorical attributes (`OneHotEncoder`) and standardizes continuous numerical variables (`StandardScaler`) via an automated `ColumnTransformer`.
4. **Data Mining & Model Training:** Evaluates 5 regression algorithms trained under 5-Fold Cross-Validation:
   - Linear Regression (Baseline)
   - Ridge Regression (L2 Regularized)
   - Decision Tree Regressor
   - Random Forest Regressor (Ensemble Bagging)
   - Gradient Boosting Regressor (Ensemble Boosting)
5. **Interpretation & Evaluation:** Inverts log-predictions back to USD ($\exp(x) - 1$) and evaluates real dollar metrics ($R^2$, RMSE, MAE, MAPE), generating high-resolution diagnostic plots for model auditing.

---

## 🛠 Project Architecture: Dual-Script System

This codebase is structured into two entry points to satisfy both backend report verification and live presentation demonstration requirements:

| Script Name | Environment | Purpose & Use Case | Output Artifacts |
| :--- | :--- | :--- | :--- |
| **`ames_price_prediction.py`** | Standalone Terminal (CLI) | Headless machine learning pipeline for fast automated execution, CV score calculation, and static asset generation for report appendices. | `model_evaluation_metrics.csv`<br>`output_plots/*.png` |
| **`app.py`** | Streamlit Web App (GUI) | Full-stack interactive web application built for live lecturer demonstrations and video walkthroughs. Allows real-time parameter tuning and multi-model comparison. | Interactive Browser UI (`localhost:8501`) |

---

## 📊 Model Performance Evaluation Summary

Below is the comparative evaluation matrix on holdout test data ($20\%$ split) across all five evaluated regression algorithms:

| Model | Test $R^2$ Score | Test RMSE ($) | Test MAE ($) | Test MAPE (%) | CV RMSE (log) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.9481** | **$20,447.32** | **$13,360.60** | **7.33%** | **0.0744** |
| **Ridge Regression** | 0.9590 | $18,187.72 | $12,569.25 | 7.16% | 0.0721 |
| **Linear Regression** | 0.9572 | $18,565.30 | $12,934.68 | 7.46% | 0.0722 |
| **Random Forest Regressor** | 0.9167 | $25,917.40 | $15,936.88 | 8.70% | 0.0836 |
| **Decision Tree Regressor** | 0.8496 | $34,816.41 | $23,586.62 | 13.20% | 0.1150 |

---

## 📁 Repository Structure

```text
.
├── ames_price_prediction.py      # Standalone CLI execution script
├── app.py                        # Full-stack interactive Streamlit web dashboard
├── AmesHousing.csv               # Primary dataset (2,930 rows, 81 columns)
├── requirements.txt              # Required Python library dependencies
├── README.md                     # Repository documentation
├── model_evaluation_metrics.csv  # Auto-generated benchmark metrics table
└── output_plots/                 # High-resolution diagnostic visualizations
    ├── model_performance_comparison.png
    ├── residual_plot.png
    └── feature_importance.png
