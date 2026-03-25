# Task 3 - Time Series Analysis

This folder contains a complete Time Series Analysis workflow using the Air Passengers dataset.

## Files

- `time_series_analysis.py`: Main analysis script.
- `requirements.txt`: Dependencies.
- `report_template.md`: Template for documenting final insights.

## Workflow Included

1. Data loading and indexing by `Month`.
2. Quarterly resampling (`resample('QE').mean()`).
3. Trend and seasonality decomposition (multiplicative model).
4. Rolling smoothing with 6-month and 12-month moving averages.
5. SARIMA forecasting with train/test split (last 12 months as test).
6. RMSE evaluation on test window.
7. Visual exports (raw series, decomposition, moving averages, forecast).
8. Markdown report generation with business-style insights.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python time_series_analysis.py --input airline-passengers.csv --output-dir ts_outputs --report-name time_series_report.md
```

## Outputs

- `ts_outputs/time_series_report.md`
- `ts_outputs/plots/*.png`
- `ts_outputs/tables/*.csv`

## Notes

- Input CSV must contain columns `Month` and `Passengers`.
- SARIMA is configured as `(2,1,1)(1,1,1,12)` to match the task description.
- You can test alternate model orders for tuning and compare RMSE.
- For automatic parameter selection, use `pmdarima.auto_arima`.
