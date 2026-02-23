# Time Series Forecasting for Brazilian Social Security Revenue

Research project (PIVIC) applying deep learning and gradient boosting methods to forecast monthly Brazilian pension fund revenue (*receita previdenciária*) using historical data from 2003 to 2024.

## Overview

**Objective**: Build accurate time series models to predict monthly pension revenue and generate long-term projections (up to 30 years).

**Data**: 251 monthly observations (2003–2024), ranging from ~R$9k to ~R$110k.

**Key challenge**: Early models saturated at the ~R$90k barrier due to scaling limitations. The research systematically developed transformations and ensemble strategies to overcome this.

## Repository Structure

```
padronizacao_full/        # Full-series standardization (entire series transformed before split)
├── minmaxscaler/         # MinMaxScaler experiments (phases 1–8)
└── robustscaler/         # RobustScaler experiments (phases 5–7)

padronizacao_part/        # Partial standardization (scaler fitted only on training data)
├── minmaxscaler/         # MinMaxScaler experiments (phases 5–6)
└── standardscaler/       # StandardScaler experiments (phases 5–6)
```

Each scaler directory contains numbered notebooks (`faseN_*.ipynb`) and an `archive/` folder with intermediate outputs (results, plots, prediction CSVs).

## Research Phases

| Phase | Notebook | Description |
|-------|----------|-------------|
| 1 | `archive/fase1.ipynb` | Baseline LSTM with log transform + MinMaxScaler |
| 2 | `archive/fase2*.ipynb` | Window size optimization |
| 3 | `archive/fase3*.ipynb` | Standardization strategy comparison |
| 4 | `archive/fase4*.ipynb` | Individual model evaluation: GRU, LSTM, RNN with walk-forward validation |
| 5 | `fase5_comparativo.ipynb` | Transformation comparison: absolute, difference, log-return, return % |
| 6 | `fase6gru-gbrt.ipynb` | Diversified ensemble (GRU + GBRT) with seasonal lag-12 differentiation |
| 7 | `fase7refino.ipynb` | GBRT feature engineering + grid search hyperparameter optimization |
| 8 | `fase8projecao.ipynb` | 30-year projection with bootstrap confidence bands (P10–P90) |

## Models

- **GRU / LSTM / RNN** — Recurrent neural networks with walk-forward refit (6-month intervals)
- **GBRT** — Gradient Boosting Regression Trees with engineered features (momentum, seasonal ratios, moving averages)
- **Adaptive Ensemble (GRU + GBRT)** — Weighted combination with rolling-window error adjustment

## Key Results

| Version | Best Model | R² |
|---------|------------|----|
| v1 | Baseline LSTM | 0.1355 |
| v3 | Return % transform | 0.5268 |
| v4 | Log-return + RobustScaler | 0.5497 |
| v6 | Ensemble GRU+GBRT + Seasonal lag-12 | 0.6583 |
| **v7** | **GBRT + Feature engineering (final)** | **0.6656** |

The seasonal lag-12 transformation — comparing each month to the same month of the previous year — proved to be the most effective target engineering strategy.

## Requirements

- Python 3.x
- TensorFlow / Keras
- scikit-learn
- pandas, numpy
- Optuna (hyperparameter search)
- matplotlib, seaborn
- openpyxl (Excel output)
