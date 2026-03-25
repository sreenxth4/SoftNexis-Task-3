import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task-3 Time Series Analysis pipeline for Air Passengers dataset"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to airline-passengers.csv with columns Month,Passengers",
    )
    parser.add_argument(
        "--output-dir",
        default="ts_outputs",
        help="Directory to save plots, tables, and report",
    )
    parser.add_argument(
        "--report-name",
        default="time_series_report.md",
        help="Markdown report file name",
    )
    return parser.parse_args()


def ensure_output_dirs(output_dir: Path) -> Dict[str, Path]:
    plots_dir = output_dir / "plots"
    tables_dir = output_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    return {"root": output_dir, "plots": plots_dir, "tables": tables_dir}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Month"], index_col="Month")
    if "Passengers" not in df.columns:
        raise ValueError("Input file must contain a 'Passengers' column.")
    df = df.sort_index()
    return df


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["MA_6"] = df["Passengers"].rolling(window=6).mean()
    df["MA_12"] = df["Passengers"].rolling(window=12).mean()
    return df


def plot_raw_series(df: pd.DataFrame, plots_dir: Path) -> Path:
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df["Passengers"], label="Passengers", color="tab:blue")
    plt.title("Monthly Airline Passengers (Raw Series)")
    plt.xlabel("Month")
    plt.ylabel("Passengers")
    plt.legend()
    plt.tight_layout()
    path = plots_dir / "raw_time_series.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_moving_averages(df: pd.DataFrame, plots_dir: Path) -> Path:
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df["Passengers"], label="Actual", color="tab:blue")
    plt.plot(df.index, df["MA_6"], label="6-Month MA", linestyle="--", color="tab:orange")
    plt.plot(df.index, df["MA_12"], label="12-Month MA", color="tab:red")
    plt.title("Moving Averages Smoothing")
    plt.xlabel("Month")
    plt.ylabel("Passengers")
    plt.legend()
    plt.tight_layout()
    path = plots_dir / "moving_averages.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def decompose_series(df: pd.DataFrame, plots_dir: Path, model: str = "multiplicative") -> Tuple[Path, pd.DataFrame]:
    decomposition = seasonal_decompose(df["Passengers"], model=model, period=12)
    fig = decomposition.plot()
    fig.set_size_inches(12, 8)
    path = plots_dir / f"decomposition_{model}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)

    components = pd.DataFrame(
        {
            "observed": decomposition.observed,
            "trend": decomposition.trend,
            "seasonal": decomposition.seasonal,
            "resid": decomposition.resid,
        }
    )
    return path, components


def run_sarima_forecast(df: pd.DataFrame) -> Dict[str, object]:
    train = df.iloc[:-12]
    test = df.iloc[-12:]

    model = ARIMA(
        train["Passengers"],
        order=(2, 1, 1),
        seasonal_order=(1, 1, 1, 12),
    )
    result = model.fit()

    forecast = result.forecast(steps=12)
    rmse = float(np.sqrt(mean_squared_error(test["Passengers"], forecast)))

    return {
        "train": train,
        "test": test,
        "forecast": forecast,
        "model_result": result,
        "rmse": rmse,
    }


def plot_forecast(forecast_data: Dict[str, object], plots_dir: Path) -> Path:
    train = forecast_data["train"]
    test = forecast_data["test"]
    forecast = forecast_data["forecast"]
    rmse = forecast_data["rmse"]

    plt.figure(figsize=(12, 6))
    plt.plot(train.index, train["Passengers"], label="Training Data", color="tab:gray")
    plt.plot(test.index, test["Passengers"], label="Actual", color="tab:blue")
    plt.plot(test.index, forecast, label="Forecast", color="tab:red", linestyle="--")
    plt.fill_between(test.index, forecast * 0.8, forecast * 1.2, alpha=0.2, color="tab:red")
    plt.title(f"SARIMA Forecast vs Actual (RMSE={rmse:.1f})")
    plt.xlabel("Month")
    plt.ylabel("Passengers")
    plt.legend()
    plt.tight_layout()
    path = plots_dir / "sarima_forecast.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def compute_business_insights(df: pd.DataFrame, forecast_data: Dict[str, object]) -> Dict[str, float]:
    yearly = df["Passengers"].resample("YE").mean()
    if len(yearly) >= 2:
        yoy_growth = ((yearly.iloc[-1] / yearly.iloc[-2]) - 1.0) * 100.0
    else:
        yoy_growth = np.nan

    monthly = df["Passengers"].copy()
    month_avg = monthly.groupby(monthly.index.month).mean()
    annual_avg = monthly.mean()
    july_ratio = (month_avg.get(7, np.nan) / annual_avg) * 100.0

    forecast_mean = float(np.mean(forecast_data["forecast"]))

    return {
        "yoy_growth_pct_latest": float(yoy_growth) if not np.isnan(yoy_growth) else np.nan,
        "july_vs_annual_avg_pct": float(july_ratio) if not np.isnan(july_ratio) else np.nan,
        "forecast_next_12m_avg": forecast_mean,
        "rmse": float(forecast_data["rmse"]),
    }


def save_tables(
    df: pd.DataFrame,
    quarterly: pd.DataFrame,
    decomposition_components: pd.DataFrame,
    forecast_data: Dict[str, object],
    insights: Dict[str, float],
    tables_dir: Path,
) -> List[Path]:
    outputs: List[Path] = []

    series_path = tables_dir / "prepared_series_with_ma.csv"
    df.to_csv(series_path)
    outputs.append(series_path)

    quarterly_path = tables_dir / "quarterly_mean.csv"
    quarterly.to_csv(quarterly_path)
    outputs.append(quarterly_path)

    decomp_path = tables_dir / "decomposition_components.csv"
    decomposition_components.to_csv(decomp_path)
    outputs.append(decomp_path)

    forecast_compare = pd.DataFrame(
        {
            "actual": forecast_data["test"]["Passengers"],
            "forecast": forecast_data["forecast"],
        }
    )
    forecast_path = tables_dir / "forecast_vs_actual_last12.csv"
    forecast_compare.to_csv(forecast_path)
    outputs.append(forecast_path)

    insight_path = tables_dir / "key_metrics.csv"
    pd.DataFrame([insights]).to_csv(insight_path, index=False)
    outputs.append(insight_path)

    return outputs


def build_report(
    report_path: Path,
    df: pd.DataFrame,
    plot_paths: List[Path],
    table_paths: List[Path],
    insights: Dict[str, float],
) -> None:
    start = df.index.min().strftime("%Y-%m")
    end = df.index.max().strftime("%Y-%m")

    lines: List[str] = []
    lines.append("# Time Series Analysis Report - Air Passengers")
    lines.append("")
    lines.append("## 1. Dataset Overview")
    lines.append(f"- Time range: {start} to {end}")
    lines.append(f"- Number of observations: {df.shape[0]}")
    lines.append("- Frequency: Monthly")
    lines.append("")
    lines.append("## 2. Methods Applied")
    lines.append("- Quarterly resampling (mean)")
    lines.append("- Seasonal decomposition (multiplicative)")
    lines.append("- 6-month and 12-month moving averages")
    lines.append("- SARIMA(2,1,1)(1,1,1,12) forecast for final 12 months")
    lines.append("")
    lines.append("## 3. Key Insights")
    lines.append(f"- Latest YoY growth (annual mean): {insights['yoy_growth_pct_latest']:.2f}%")
    lines.append(f"- July versus annual average: {insights['july_vs_annual_avg_pct']:.2f}%")
    lines.append(f"- Forecast horizon average (next 12 months): {insights['forecast_next_12m_avg']:.2f}")
    lines.append(f"- RMSE on test window: {insights['rmse']:.2f}")
    lines.append("")
    lines.append("## 4. Generated Plots")
    for p in plot_paths:
        lines.append(f"- {p.name}")
    lines.append("")
    lines.append("## 5. Generated Tables")
    for t in table_paths:
        lines.append(f"- {t.name}")
    lines.append("")
    lines.append("## 6. Recommendations")
    lines.append("- Prepare additional capacity during seasonal peaks (Q3).")
    lines.append("- Monitor yearly growth for fleet/route planning.")
    lines.append("- Consider auto-parameter tuning with pmdarima for alternative model selection.")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    dirs = ensure_output_dirs(output_dir)

    df = load_data(args.input)
    print("Data Head:\n", df.head())

    quarterly = df.resample("QE").mean()

    raw_plot = plot_raw_series(df, dirs["plots"])

    prepared = add_moving_averages(df)
    ma_plot = plot_moving_averages(prepared, dirs["plots"])

    decomp_plot, decomp_components = decompose_series(prepared, dirs["plots"], model="multiplicative")

    forecast_data = run_sarima_forecast(prepared)
    forecast_plot = plot_forecast(forecast_data, dirs["plots"])

    insights = compute_business_insights(prepared, forecast_data)

    table_paths = save_tables(
        prepared,
        quarterly,
        decomp_components,
        forecast_data,
        insights,
        dirs["tables"],
    )

    plot_paths = [raw_plot, decomp_plot, ma_plot, forecast_plot]

    report_path = dirs["root"] / args.report_name
    build_report(report_path, prepared, plot_paths, table_paths, insights)

    print("\nTime series analysis complete.")
    print(f"Report: {report_path}")
    print(f"Plots: {dirs['plots']}")
    print(f"Tables: {dirs['tables']}")


if __name__ == "__main__":
    main()
