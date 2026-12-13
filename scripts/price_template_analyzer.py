"""
Generic Agricultural Price Template Analyzer
-------------------------------------------
Reads standardized commodity price CSV files and calculates summary statistics
and Coefficient of Variation (CV%) for user-supplied datasets.
"""

import argparse
import pandas as pd
import numpy as np


def load_price_template(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price_idr_per_kg"] = pd.to_numeric(df["price_idr_per_kg"], errors="coerce")
    return df.dropna(subset=["price_idr_per_kg"])


def summarize_prices(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        col
        for col in ["region_name", "market_level", "commodity", "quality_grade"]
        if col in df.columns
    ]
    summary = (
        df.groupby(group_cols, dropna=False)["price_idr_per_kg"]
        .agg(
            observations="count",
            mean_price="mean",
            std_dev="std",
            min_price="min",
            max_price="max",
        )
        .reset_index()
    )
    summary["cv_percent"] = np.where(
        summary["mean_price"] > 0,
        (summary["std_dev"].fillna(0) / summary["mean_price"]) * 100,
        np.nan,
    )
    return summary.round(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze agricultural price CSV template.")
    parser.add_argument(
        "--input",
        default="data/price_data_template.csv",
        help="Path to input CSV file",
    )
    args = parser.parse_args()

    data = load_price_template(args.input)
    report = summarize_prices(data)
    print(report.to_string(index=False))
