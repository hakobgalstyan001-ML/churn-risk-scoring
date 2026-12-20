\# Churn Risk Scoring



End-to-end binary classification pipeline predicting customer churn on the IBM Telco dataset (`7,043` rows, `26.5%` churn rate) with leak-free preprocessing, baseline comparison, OOF threshold optimization, and SHAP explainability.



\## Quick Start



1\. Download the IBM Telco Customer Churn dataset (`WA\_Fn-UseC\_-Telco-Customer-Churn.csv`) from Kaggle and place it in `data/`.

2\. Install dependencies and run training/evaluation:



```bash

pip install -r requirements.txt

python train.py

```



The script outputs CV/test metrics and saves four plots to `img/`: `eda.png`, `model\_eval.png`, `shap\_beeswarm.png`, and `shap\_waterfall.png`.



\## Key EDA Findings



\- \*\*By contract type:\*\* `Month-to-month` `42.7%` · `One year` `11.3%` · `Two year` `2.8%`

\- \*\*By tenure:\*\* `0–12m` `47.4%` · `13–24m` `28.7%` · `25–48m` `20.4%` · `49–72m` `9.5%`



!\[EDA](img/eda.png)



\## Modeling \& Validation



Preprocessing runs inside a scikit-learn `Pipeline` + `ColumnTransformer` fit strictly after a stratified 80/20 split (`TotalCharges` missing values for `tenure == 0` are set to `0`, remaining numeric/categorical fields are imputed and encoded inside the pipeline, and the hold-out test set is never passed to `.fit()`).



\### 5-Fold Stratified CV (Train Only)



| Model | ROC-AUC | PR-AUC | LogLoss |

| --- | --- | --- | --- |

| Dummy (prior) | `0.5000 ± 0.0000` | `0.2654 ± 0.0001` | `0.5786 ± 0.0001` |

| LogisticRegression | `0.8462 ± 0.0126` | `0.6617 ± 0.0194` | `0.4166 ± 0.0125` |

| XGBoost | `0.8468 ± 0.0102` | `0.6679 ± 0.0196` | `0.4149 ± 0.0123` |



XGBoost edges out `LogisticRegression` slightly on PR-AUC and LogLoss; the linear baseline is nearly as strong and would be a reasonable alternative if model simplicity or latency mattered more.



\### Hold-Out Test Evaluation (XGBoost)



\- \*\*ROC-AUC:\*\* `0.8457`

\- \*\*PR-AUC:\*\* `0.6571`

\- \*\*LogLoss:\*\* `0.4169`

\- \*\*Precision@Top20%:\*\* `0.6726` (`2.53x` lift over the base churn rate)



\### Threshold Optimization (Illustrative Retention Economics)



Using illustrative assumptions (`$50` offer cost, `$300` expected value saved for a true churner), the decision threshold was tuned on \*\*train out-of-fold probabilities only\*\*. The OOF optimum (`0.17`) matches the theoretical break-even probability (`50 / 300 = 0.167`).



| Strategy | Flagged | Precision | Recall | F1 | Est. Profit (Test) |

| --- | --- | --- | --- | --- | --- |

| Default (`0.50`) | `20.9%` | `0.6712` | `0.5294` | `0.5919` | `$44,650` |

| OOF-tuned (`0.17`) | `50.2%` | `0.4639` | `0.8770` | `0.6068` | `$63,050` |

| Flag everyone | `100.0%` | — | — | — | `$41,750` |



!\[Model Evaluation](img/model\_eval.png)



\## Explainability (SHAP)



!\[SHAP Beeswarm](img/shap\_beeswarm.png)

!\[SHAP Waterfall](img/shap\_waterfall.png)



\## Limitations \& Next Steps



\- \*\*Static dataset:\*\* The Telco CSV has no timestamps, so evaluation uses a stratified random split rather than a temporal split.

\- \*\*Illustrative economics:\*\* Offer cost and retention value are hypothetical parameters; real threshold selection requires campaign margin and uplift logs (observational churn risk does not equal persuadability).

\- \*\*No hyperparameter search or tests yet:\*\* Next improvements would be probability calibration checks, nested tuning, and unit tests for data loading and scoring.

