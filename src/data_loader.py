"""
Data Loading Module
===================
Handles loading, inspection, and validation of the Cognifyz Zomato dataset.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, Any
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and perform comprehensive inspection of the restaurant dataset."""

    REQUIRED_COLUMNS = [
        "Restaurant ID", "Restaurant Name", "City", "Cuisines",
        "Average Cost for two", "Price range", "Aggregate rating", "Votes",
        "Latitude", "Longitude", "Has Table booking", "Has Online delivery",
    ]

    def __init__(self, data_path: Optional[str] = None) -> None:
        """Initialize DataLoader with dataset path.

        Args:
            data_path: Path to CSV file. If None, uses default data/Dataset.csv.
        """
        if data_path is None:
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.data_path = os.path.join(base, "data", "Dataset.csv")
        else:
            self.data_path = data_path
        self.df: Optional[pd.DataFrame] = None

    def load_data(self, encoding: str = "latin-1") -> pd.DataFrame:
        """Load the CSV dataset.

        Args:
            encoding: File encoding. Default 'latin-1' for this dataset.

        Returns:
            Loaded DataFrame.

        Raises:
            FileNotFoundError: If dataset file does not exist.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at: {self.data_path}")

        self.df = pd.read_csv(self.data_path, encoding=encoding)
        logger.info(f"Loaded dataset: {self.df.shape[0]} rows x {self.df.shape[1]} columns")
        return self.df

    def inspect_data(self) -> Dict[str, Any]:
        """Perform comprehensive initial inspection of the loaded data.

        Returns:
            Dictionary containing all inspection results.

        Raises:
            ValueError: If data hasn't been loaded yet.
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        df = self.df
        return {
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.to_dict(),
            "head": df.head(5),
            "tail": df.tail(5),
            "describe_numeric": df.describe(include=[np.number]),
            "describe_all": df.describe(include="all"),
            "null_counts": df.isnull().sum().to_dict(),
            "null_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            "duplicate_count": int(df.duplicated().sum()),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
            "info_text": self._get_info_string(),
        }

    def _get_info_string(self) -> str:
        """Get string representation of DataFrame info."""
        import io
        buf = io.StringIO()
        self.df.info(buf=buf)
        return buf.getvalue()

    def get_column_summary(self) -> pd.DataFrame:
        """Generate a comprehensive summary for each column.

        Returns:
            DataFrame with column statistics.
        """
        df = self.df
        summary = pd.DataFrame({
            "dtype": df.dtypes,
            "non_null": df.count(),
            "null_count": df.isnull().sum(),
            "null_pct": (df.isnull().sum() / len(df) * 100).round(2),
            "n_unique": df.nunique(),
            "sample": [
                str(df[col].dropna().iloc[0])[:50] if not df[col].dropna().empty else "N/A"
                for col in df.columns
            ],
        })
        return summary

    def identify_column_types(self) -> Dict[str, list]:
        """Automatically identify column roles.

        Returns:
            Dictionary with categorized column names.
        """
        df = self.df
        result = {
            "numerical": [],
            "categorical": [],
            "text": [],
            "datetime": [],
            "geo": [],
            "id_columns": [],
            "target_candidates": [],
        }

        for col in df.columns:
            if df[col].dtype in ["int64", "float64"]:
                if col in ["Latitude", "Longitude"]:
                    result["geo"].append(col)
                elif col in ["Restaurant ID", "Country Code"]:
                    result["id_columns"].append(col)
                elif col in ["Aggregate rating", "Votes", "Price range", "Average Cost for two"]:
                    result["target_candidates"].append(col)
                else:
                    result["numerical"].append(col)
            elif df[col].dtype == "datetime64[ns]":
                result["datetime"].append(col)
            elif df[col].dtype == "object":
                if df[col].nunique() > 100 or df[col].str.len().mean() > 50:
                    result["text"].append(col)
                else:
                    result["categorical"].append(col)

        return result

    def load_and_inspect(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load data and return inspection results.

        Returns:
            Tuple of (DataFrame, inspection_dict).
        """
        df = self.load_data()
        info = self.inspect_data()
        return df, info

    def generate_eda_report(self) -> None:
        """Print a comprehensive EDA report to console."""
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        df = self.df
        col_types = self.identify_column_types()

        print("=" * 70)
        print("           EXPLORATORY DATA ANALYSIS REPORT")
        print("=" * 70)

        print(f"\n1. DATASET OVERVIEW")
        print(f"   Shape: {df.shape[0]} rows x {df.shape[1]} columns")
        print(f"   Memory: {round(df.memory_usage(deep=True).sum() / 1024**2, 2)} MB")
        print(f"   Duplicates: {df.duplicated().sum()}")
        print(f"   Total Missing: {df.isnull().sum().sum()}")

        print(f"\n2. COLUMN TYPES")
        for ctype, cols in col_types.items():
            if cols:
                print(f"   {ctype:20s}: {cols}")

        print(f"\n3. MISSING VALUES")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) == 0:
            print("   No missing values!")
        else:
            for col, count in missing.items():
                print(f"   {col:30s}: {count} ({count/len(df)*100:.2f}%)")

        print(f"\n4. NUMERIC SUMMARY")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        print(df[numeric_cols].describe().round(2).to_string())

        print(f"\n5. TARGET: Aggregate rating")
        print(f"   Range: {df['Aggregate rating'].min()} - {df['Aggregate rating'].max()}")
        print(f"   Mean: {df['Aggregate rating'].mean():.2f}")
        print(f"   Std:  {df['Aggregate rating'].std():.2f}")
        print(f"   Zeros: {(df['Aggregate rating'] == 0).sum()} ({(df['Aggregate rating'] == 0).mean()*100:.1f}%)")

        print(f"\n6. TOP CITIES")
        print(df["City"].value_counts().head(10).to_string())

        print(f"\n7. TOP CUISINES")
        all_cuisines = df["Cuisines"].dropna().str.split(",").explode().str.strip()
        print(all_cuisines.value_counts().head(10).to_string())

        print("\n" + "=" * 70)
