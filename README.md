# Commercial Flight Delay Prediction Using Operations & Weather Telemetry

End-to-end supervised machine learning project predicting whether a commercial flight will be delayed by 15 minutes or more (`is_delayed`), fusing **101,850 flight operational records** with hourly NOAA meteorological telemetry.

## Pipeline Overview
- **Data Cleaning:** Removed 1,845 duplicate records, filtered impossible distance/wind-speed sensor outliers, and applied median imputation for skewed weather features.
- **Feature Engineering:** Created domain-specific predictors including `is_evening` (16:00–21:00 turnaround congestion), `is_weekend`, and `severe_weather_flag`, plus One-Hot Encoding on `carrier` and `origin`.
- **Modeling & Evaluation:** Stratified 80/20 train-test split (`stratify=y`) and hyperparameter tuning via `GridSearchCV`.

## Model Comparison Results
| Model | Accuracy (%) | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 79.31% | 0.644 | 0.148 | 0.241 | 0.732 |
| **Decision Tree** | 80.99% | 0.735 | 0.222 | 0.341 | 0.757 |
| **Random Forest (Best)** | **81.16%** | **0.803** | 0.199 | 0.318 | **0.777** |

## Quick Start
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
python run_project.py
```

## Author
**Yash Kangane** — PGCP-AI, C-DAC Kharghar | [GitHub](https://github.com/YashKangne123)
