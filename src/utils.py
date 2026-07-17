"""
Utility Module
==============
Helper functions for the Cognifyz ML Internship project.
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Any
import os
import json
import logging

logger = logging.getLogger(__name__)


class Utils:
    """Collection of utility functions."""

    @staticmethod
    def ensure_dir(path: str) -> None:
        """Create directory if it doesn't exist."""
        os.makedirs(path, exist_ok=True)

    @staticmethod
    def get_project_root() -> str:
        """Return the project root directory."""
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    @staticmethod
    def save_results(results: dict, filepath: str) -> None:
        """Save results dictionary as JSON.

        Args:
            results: Dictionary to save.
            filepath: Output JSON path.
        """
        def convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            elif isinstance(obj, (np.floating,)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict()
            elif isinstance(obj, pd.Series):
                return obj.to_dict()
            return str(obj)

        Utils.ensure_dir(os.path.dirname(filepath))
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=convert)
        logger.info(f"Results saved: {filepath}")

    @staticmethod
    def print_metrics(metrics: dict, title: str = "Metrics") -> None:
        """Pretty-print model metrics.

        Args:
            metrics: Dictionary of metric_name → value.
            title: Title for the display block.
        """
        print(f"\n{'=' * 50}")
        print(f"  {title}")
        print(f"{'=' * 50}")
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                print(f"  {key:.<30} {value:.4f}")
            else:
                print(f"  {key:.<30} {value}")
        print(f"{'=' * 50}\n")

    @staticmethod
    def compare_models(results: dict, metric: str = "R2") -> pd.DataFrame:
        """Compare models by a specific metric.

        Args:
            results: Dictionary of model results.
            metric: Metric key to compare.

        Returns:
            Sorted comparison DataFrame.
        """
        rows = []
        for name, res in results.items():
            if metric in res:
                rows.append({"Model": name, metric: res[metric]})
        df = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
        return df

    @staticmethod
    def format_number(n: float) -> str:
        """Format large numbers with commas."""
        return f"{n:,.0f}"
