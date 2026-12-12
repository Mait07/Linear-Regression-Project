# Medical Insurance Cost Prediction

End-to-end regression project that predicts individual medical insurance charges from demographic and lifestyle features, then explains each prediction with SHAP.

## Problem
Insurers need to price policies fairly and justify each price. This project models annual medical charges from age, sex, BMI, number of children, smoking status and region, and identifies which factors drive cost.

## Dataset
[Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance): 1,338 records, 7 columns (1 duplicate removed).

## Approach
1. **EDA**: target distribution (strong right skew → log transform), charges by smoker/sex/region, the smoker × BMI interaction
2. **Preprocessing**: scikit-learn `Pipeline` + `ColumnTransformer` (StandardScaler for numeric, One-Hot for categorical)
3. **Assumption checks** (OLS on log charges): VIF, residual plots, Q-Q plot, Breusch-Pagan, Shapiro-Wilk
4. **Models**: Linear, Ridge, Lasso, SVR (on log target) and Random Forest, compared with 5-fold CV and a hold-out test set
5. **Tuning**: GridSearchCV on Random Forest
6. **Explainability**: feature importance, SHAP summary and waterfall plots
7. **Saved model** (`joblib`), ready for a Streamlit app

## Results (test set, 20% hold-out)

| Model | CV R² | Test R² | Adj. R² | RMSE | MAE |
|---|---|---|---|---|---|
| **Random Forest (tuned)** | **0.844** | **0.903** | **0.900** | **4,226** | **2,459** |
| Random Forest | 0.819 | 0.880 | 0.876 | 4,693 | 2,639 |
| SVR | 0.789 | 0.859 | 0.855 | 5,081 | 2,343 |
| Ridge | 0.477 | 0.721 | 0.712 | 7,165 | 3,754 |
| Lasso | 0.475 | 0.720 | 0.711 | 7,173 | 3,755 |
| Linear Regression | 0.467 | 0.718 | 0.709 | 7,198 | 3,756 |

## Key insights
- **Smoking is the dominant cost driver**, followed by BMI and age.
- Smokers with BMI > 30 form a distinct high-cost group. This interaction breaks linear-model assumptions (heteroscedastic, non-normal residuals), which is why tree-based models win.
- SHAP gives a per-person explanation of each predicted charge, which matters for transparent pricing.

## Interactive dashboard (Streamlit)
**Live demo:** _add your Streamlit Cloud link here_

- **Prediction:** enter age, sex, height/weight (BMI is calculated for you), children, smoker and region to get the predicted charges and where they rank against the dataset
- **What-if scenarios:** see how the cost changes if the person quits smoking, reaches a healthy BMI, or is 10 years older
- **Why this prediction?** A SHAP waterfall chart showing what pushes this person's cost up or down
- **Explore the data:** interactive Plotly charts
- **Model performance:** actual vs predicted, feature importance, test metrics

## Run it
```bash
pip install -r requirements.txt
jupyter notebook insurance_cost_prediction.ipynb   # full analysis
streamlit run app.py                               # dashboard
```
Or open the notebook in Google Colab. The data loads directly from a URL.

## Tech stack
Python · pandas · scikit-learn · statsmodels · SHAP · Streamlit · Plotly · matplotlib · seaborn
