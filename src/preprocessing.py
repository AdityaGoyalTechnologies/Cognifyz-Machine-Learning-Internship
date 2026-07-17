"""
Data Preprocessing Module
=========================
Handles cleaning, feature engineering, and encoding for the Zomato dataset.
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple, Dict
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Professional data preprocessing for the Cognifyz restaurant dataset."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Initialize preprocessor with raw DataFrame.

        Args:
            df: Raw DataFrame to preprocess.
        """
        self.df = df.copy()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.preprocessing_log: List[str] = []

    def log(self, message: str) -> None:
        """Log a preprocessing step."""
        self.preprocessing_log.append(message)
        logger.info(message)

    # ── Cleaning ──────────────────────────────────────────────────────────

    def clean_empty_strings(self) -> pd.DataFrame:
        """Replace empty strings with NaN across object columns."""
        for col in self.df.select_dtypes(include=["object"]).columns:
            before = self.df[col].isnull().sum()
            self.df[col] = self.df[col].replace(r"^\s*$", np.nan, regex=True)
            after = self.df[col].isnull().sum()
            if after > before:
                self.log(f"clean_empty_strings: '{col}' - {after - before} empty strings → NaN")
        return self.df

    def fix_column_names(self) -> pd.DataFrame:
        """Fix column names: strip whitespace, remove BOM characters."""
        self.df.columns = [col.strip().lstrip("\ufeff") for col in self.df.columns]
        self.log("fix_column_names: Cleaned column names")
        return self.df

    def remove_duplicates(self) -> pd.DataFrame:
        """Remove exact duplicate rows."""
        before = len(self.df)
        self.df.drop_duplicates(inplace=True)
        removed = before - len(self.df)
        self.log(f"remove_duplicates: Removed {removed} duplicate rows")
        return self.df

    def handle_missing_values(self) -> pd.DataFrame:
        """Handle missing values with appropriate strategies.

        - Cuisines (9 missing): Fill with 'Other'
        - Numeric: Fill with median
        - Categorical: Fill with mode
        """
        initial_nulls = self.df.isnull().sum().sum()

        if "Cuisines" in self.df.columns:
            missing_cuisines = self.df["Cuisines"].isnull().sum()
            if missing_cuisines > 0:
                self.df["Cuisines"].fillna("Other", inplace=True)
                self.log(f"handle_missing: Filled {missing_cuisines} missing Cuisines with 'Other'")

        for col in self.df.columns:
            null_count = self.df[col].isnull().sum()
            if null_count == 0:
                continue
            if self.df[col].dtype in ["float64", "int64"]:
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                self.log(f"handle_missing: '{col}' - filled {null_count} with median ({median_val:.2f})")
            else:
                mode_val = self.df[col].mode()
                if len(mode_val) > 0:
                    self.df[col].fillna(mode_val.iloc[0], inplace=True)
                    self.log(f"handle_missing: '{col}' - filled {null_count} with mode")

        final_nulls = self.df.isnull().sum().sum()
        self.log(f"handle_missing: {initial_nulls} → {final_nulls} missing values remaining")
        return self.df

    def handle_outliers(self, columns: Optional[List[str]] = None,
                        method: str = "iqr", threshold: float = 1.5) -> pd.DataFrame:
        """Handle outliers using IQR capping (winsorization).

        Args:
            columns: Columns to check. If None, checks all numeric except ID columns.
            method: Detection method ('iqr').
            threshold: IQR multiplier for bounds.

        Returns:
            DataFrame with outliers capped.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
            columns = [c for c in columns if c not in ["Restaurant ID", "Country Code",
                                                         "Latitude", "Longitude"]]

        total_capped = 0
        for col in columns:
            if col not in self.df.columns:
                continue
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR

            below = (self.df[col] < lower).sum()
            above = (self.df[col] > upper).sum()
            capped = below + above

            self.df[col] = self.df[col].clip(lower=lower, upper=upper)
            total_capped += capped
            if capped > 0:
                self.log(f"handle_outliers: '{col}' - capped {capped} values")

        self.log(f"handle_outliers: Total capped = {total_capped}")
        return self.df

    def fix_data_types(self) -> pd.DataFrame:
        """Ensure correct data types for key columns."""
        if "Has Table booking" in self.df.columns:
            self.df["Has Table booking"] = self.df["Has Table booking"].map({"Yes": 1, "No": 0})
            self.log("fix_types: Has Table booking → binary (1/0)")

        if "Has Online delivery" in self.df.columns:
            self.df["Has Online delivery"] = self.df["Has Online delivery"].map({"Yes": 1, "No": 0})
            self.log("fix_types: Has Online delivery → binary (1/0)")

        if "Is delivering now" in self.df.columns:
            self.df["Is delivering now"] = self.df["Is delivering now"].map({"Yes": 1, "No": 0})
            self.log("fix_types: Is delivering now → binary (1/0)")

        if "Switch to order menu" in self.df.columns:
            self.df["Switch to order menu"] = self.df["Switch to order menu"].map({"Yes": 1, "No": 0})
            self.log("fix_types: Switch to order menu → binary (1/0)")

        return self.df

    def full_clean(self) -> pd.DataFrame:
        """Execute complete cleaning pipeline.

        Returns:
            Cleaned DataFrame.
        """
        self.log("=" * 50)
        self.log("STARTING FULL CLEANING PIPELINE")
        self.log("=" * 50)
        self.fix_column_names()
        self.clean_empty_strings()
        self.fix_data_types()
        self.remove_duplicates()
        self.handle_missing_values()
        self.log("=" * 50)
        self.log("CLEANING COMPLETE")
        self.log("=" * 50)
        return self.df

    # ── Feature Engineering ───────────────────────────────────────────────

    def engineer_cuisine_features(self) -> pd.DataFrame:
        """Create cuisine-based features."""
        if "Cuisines" not in self.df.columns:
            return self.df

        self.df["cuisine_count"] = self.df["Cuisines"].apply(
            lambda x: len(str(x).split(",")) if pd.notna(x) else 0
        )
        self.df["primary_cuisine"] = self.df["Cuisines"].apply(
            lambda x: str(x).strip().split(",")[0].strip() if pd.notna(x) else "Other"
        )
        self.log("engineer_cuisine: Created cuisine_count, primary_cuisine")
        return self.df

    def engineer_cost_features(self) -> pd.DataFrame:
        """Create cost-based features."""
        if "Average Cost for two" not in self.df.columns:
            return self.df

        self.df["cost_log"] = np.log1p(self.df["Average Cost for two"])
        self.df["cost_category"] = pd.cut(
            self.df["Average Cost for two"],
            bins=[-1, 200, 500, 1000, 3000, float("inf")],
            labels=["Budget", "Economy", "Mid-Range", "Premium", "Luxury"],
            include_lowest=True,
        )
        self.log("engineer_cost: Created cost_log, cost_category")
        return self.df

    def engineer_rating_features(self) -> pd.DataFrame:
        """Create rating-based features."""
        if "Aggregate rating" not in self.df.columns:
            return self.df

        self.df["rating_category"] = pd.cut(
            self.df["Aggregate rating"],
            bins=[-0.1, 0, 2.0, 3.0, 4.0, 5.0],
            labels=["Not Rated", "Poor", "Average", "Good", "Excellent"],
            include_lowest=True,
        )
        self.df["is_rated"] = (self.df["Aggregate rating"] > 0).astype(int)
        self.log("engineer_rating: Created rating_category, is_rated")
        return self.df

    def engineer_popularity_features(self) -> pd.DataFrame:
        """Create popularity-based features."""
        if "Votes" in self.df.columns and "Aggregate rating" in self.df.columns:
            self.df["vote_log"] = np.log1p(self.df["Votes"])
            self.df["popularity_score"] = (
                self.df["Votes"].fillna(0) * self.df["Aggregate rating"].fillna(0)
            )
            self.df["is_popular"] = (self.df["Votes"] > self.df["Votes"].median()).astype(int)
            self.log("engineer_popularity: Created vote_log, popularity_score, is_popular")
        return self.df

    def engineer_location_features(self) -> pd.DataFrame:
        """Create location-based features from Latitude/Longitude."""
        if "Latitude" in self.df.columns and "Longitude" in self.df.columns:
            from sklearn.cluster import KMeans

            valid = self.df["Latitude"].notna() & self.df["Longitude"].notna()
            if valid.sum() > 10:
                coords = self.df.loc[valid, ["Latitude", "Longitude"]].values
                kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
                self.df.loc[valid, "geo_cluster"] = kmeans.fit_predict(coords)
                self.df["geo_cluster"] = self.df["geo_cluster"].fillna(-1).astype(int)
                self.log("engineer_location: Created geo_cluster (KMeans k=10)")
        return self.df

    def engineer_all_features(self) -> pd.DataFrame:
        """Run all feature engineering steps."""
        self.log("=" * 50)
        self.log("STARTING FEATURE ENGINEERING")
        self.log("=" * 50)
        self.engineer_cuisine_features()
        self.engineer_cost_features()
        self.engineer_rating_features()
        self.engineer_popularity_features()
        self.engineer_location_features()
        self.log("=" * 50)
        self.log("FEATURE ENGINEERING COMPLETE")
        self.log("=" * 50)
        return self.df

    # ── Encoding ──────────────────────────────────────────────────────────

    def encode_categorical(self, columns: Optional[List[str]] = None,
                           method: str = "label") -> pd.DataFrame:
        """Encode categorical variables.

        Args:
            columns: Columns to encode. If None, encodes all object/category columns.
            method: 'label' or 'onehot'.

        Returns:
            DataFrame with encoded features.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=["object", "category"]).columns.tolist()
            columns = [c for c in columns if c not in ["Rating color", "Rating text",
                                                         "Currency", "Address",
                                                         "Locality", "Locality Verbose"]]

        if method == "label":
            for col in columns:
                if col in self.df.columns:
                    le = LabelEncoder()
                    self.df[col] = le.fit_transform(self.df[col].astype(str))
                    self.label_encoders[col] = le
                    self.log(f"encode_label: '{col}' → {len(le.classes_)} classes")
        elif method == "onehot":
            self.df = pd.get_dummies(self.df, columns=columns, drop_first=True)
            self.log(f"encode_onehot: Encoded {len(columns)} columns")

        return self.df

    def scale_features(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Scale numerical features using StandardScaler.

        Args:
            columns: Columns to scale. If None, scales all numeric except targets.

        Returns:
            DataFrame with scaled features.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
            columns = [c for c in columns if c not in [
                "Restaurant ID", "Country Code", "Aggregate rating",
                "Rating color" if "Rating color" in self.df.columns else ""
            ]]

        valid_cols = [c for c in columns if c in self.df.columns]
        self.df[valid_cols] = self.scaler.fit_transform(self.df[valid_cols])
        self.log(f"scaled: {len(valid_cols)} features")
        return self.df

    # ── Utilities ─────────────────────────────────────────────────────────

    def get_processed_data(self) -> pd.DataFrame:
        """Return the processed DataFrame."""
        return self.df

    def get_feature_target_split(self, target: str,
                                  features: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Split data into features (X) and target (y).

        Args:
            target: Target column name.
            features: Feature column names. If None, uses all except target and ID columns.

        Returns:
            Tuple of (X, y).
        """
        exclude = {"Restaurant ID", target}
        if features is None:
            features = [c for c in self.df.columns if c not in exclude]
        X = self.df[features].copy()
        y = self.df[target].copy()
        return X, y

    def print_log(self) -> None:
        """Print the full preprocessing log."""
        print("\n".join(self.preprocessing_log))
