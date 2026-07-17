"""
Visualization Module
====================
Professional visualizations for restaurant data analysis.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional
import os
import logging

logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 100,
})


class Visualizer:
    """Generate publication-quality visualizations."""

    def __init__(self, output_dir: Optional[str] = None) -> None:
        """Initialize with output directory.

        Args:
            output_dir: Directory for saving figures.
        """
        if output_dir is None:
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.output_dir = os.path.join(base, "outputs", "figures")
        else:
            self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def save_fig(self, name: str, dpi: int = 300) -> None:
        """Save current figure and close."""
        path = os.path.join(self.output_dir, name)
        plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close()
        logger.info(f"Saved: {path}")

    # ── Distribution Plots ────────────────────────────────────────────────

    def plot_rating_distribution(self, df: pd.DataFrame) -> None:
        """Plot Aggregate rating distribution with histogram + KDE."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        data = df["Aggregate rating"]

        axes[0].hist(data, bins=30, color="#2196F3", edgecolor="white", alpha=0.8)
        axes[0].axvline(data.mean(), color="red", linestyle="--", linewidth=2,
                        label=f"Mean: {data.mean():.2f}")
        axes[0].axvline(data.median(), color="orange", linestyle="--", linewidth=2,
                        label=f"Median: {data.median():.2f}")
        axes[0].set_title("Rating Distribution (Histogram)")
        axes[0].set_xlabel("Aggregate Rating")
        axes[0].set_ylabel("Frequency")
        axes[0].legend()

        sns.kdeplot(data=data, ax=axes[1], fill=True, color="#2196F3", alpha=0.5)
        axes[1].set_title("Rating Distribution (KDE)")
        axes[1].set_xlabel("Aggregate Rating")
        axes[1].set_ylabel("Density")

        plt.suptitle("Distribution of Restaurant Ratings", fontsize=16, y=1.02)
        plt.tight_layout()
        self.save_fig("01_rating_distribution.png")

    def plot_price_distribution(self, df: pd.DataFrame) -> None:
        """Plot price range distribution."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        price_counts = df["Price range"].value_counts().sort_index()
        colors = sns.color_palette("YlGn", len(price_counts))
        axes[0].bar(price_counts.index.astype(str), price_counts.values, color=colors,
                    edgecolor="white")
        axes[0].set_title("Price Range Distribution")
        axes[0].set_xlabel("Price Range (1=Budget, 4=Premium)")
        axes[0].set_ylabel("Count")
        for i, (idx, val) in enumerate(price_counts.items()):
            axes[0].text(i, val + 20, str(val), ha="center", fontweight="bold")

        cost_data = df["Average Cost for two"]
        axes[1].hist(cost_data, bins=50, color="#4CAF50", edgecolor="white", alpha=0.8)
        axes[1].axvline(cost_data.median(), color="red", linestyle="--", linewidth=2,
                        label=f"Median: {cost_data.median():.0f}")
        axes[1].set_title("Average Cost Distribution (for two)")
        axes[1].set_xlabel("Cost (INR)")
        axes[1].set_ylabel("Frequency")
        axes[1].legend()

        plt.suptitle("Restaurant Price Analysis", fontsize=16, y=1.02)
        plt.tight_layout()
        self.save_fig("02_price_distribution.png")

    def plot_votes_distribution(self, df: pd.DataFrame) -> None:
        """Plot votes distribution."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        votes = df["Votes"]
        axes[0].hist(votes, bins=50, color="#FF9800", edgecolor="white", alpha=0.8)
        axes[0].set_title("Votes Distribution")
        axes[0].set_xlabel("Votes")
        axes[0].set_ylabel("Frequency")

        sns.boxplot(data=votes, ax=axes[1], color="#FF9800", orient="v")
        axes[1].set_title("Votes Box Plot")
        axes[1].set_ylabel("Votes")

        plt.suptitle("Restaurant Votes Analysis", fontsize=16, y=1.02)
        plt.tight_layout()
        self.save_fig("03_votes_distribution.png")

    # ── Categorical Plots ─────────────────────────────────────────────────

    def plot_top_cuisines(self, df: pd.DataFrame, top_n: int = 15) -> None:
        """Plot top cuisines by frequency."""
        all_cuisines = df["Cuisines"].dropna().str.split(",").explode().str.strip()
        counts = all_cuisines.value_counts().head(top_n)

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = sns.color_palette("viridis", len(counts))
        bars = ax.barh(range(len(counts)), counts.values, color=colors)
        ax.set_yticks(range(len(counts)))
        ax.set_yticklabels(counts.index)
        ax.set_xlabel("Count")
        ax.set_title(f"Top {top_n} Most Popular Cuisines")
        ax.invert_yaxis()
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontweight="bold")
        plt.tight_layout()
        self.save_fig("04_top_cuisines.png")

    def plot_top_cities(self, df: pd.DataFrame, top_n: int = 15) -> None:
        """Plot top cities by restaurant count."""
        counts = df["City"].value_counts().head(top_n)

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = sns.color_palette("coolwarm", len(counts))
        bars = ax.barh(range(len(counts)), counts.values, color=colors)
        ax.set_yticks(range(len(counts)))
        ax.set_yticklabels(counts.index)
        ax.set_xlabel("Number of Restaurants")
        ax.set_title(f"Top {top_n} Cities by Restaurant Count")
        ax.invert_yaxis()
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontweight="bold")
        plt.tight_layout()
        self.save_fig("05_top_cities.png")

    def plot_online_delivery(self, df: pd.DataFrame) -> None:
        """Plot online delivery and table booking analysis."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for i, col in enumerate(["Has Online delivery", "Has Table booking"]):
            if col in df.columns:
                vc = df[col].value_counts()
                labels = ["Yes" if k == 1 else "No" for k in vc.index]
                colors = ["#4ECDC4", "#FF6B6B"] if col == "Has Online delivery" else ["#45B7D1", "#96CEB4"]
                axes[i].pie(vc.values, labels=labels, autopct="%1.1f%%",
                            colors=colors, startangle=90, explode=(0.05, 0))
                axes[i].set_title(col.replace("_", " "))

        plt.suptitle("Service Availability Analysis", fontsize=16, y=1.02)
        plt.tight_layout()
        self.save_fig("06_service_analysis.png")

    def plot_rating_by_city(self, df: pd.DataFrame, top_n: int = 10) -> None:
        """Plot average rating by city."""
        city_stats = df.groupby("City").agg(
            avg_rating=("Aggregate rating", "mean"),
            count=("Restaurant ID", "count"),
        ).query("count >= 10").sort_values("avg_rating", ascending=False).head(top_n)

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = sns.color_palette("RdYlGn", len(city_stats))
        bars = ax.barh(range(len(city_stats)), city_stats["avg_rating"], color=colors)
        ax.set_yticks(range(len(city_stats)))
        ax.set_yticklabels(city_stats.index)
        ax.set_xlabel("Average Rating")
        ax.set_title(f"Top {top_n} Cities by Average Rating")
        ax.invert_yaxis()
        for bar, val in zip(bars, city_stats["avg_rating"]):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontweight="bold")
        plt.tight_layout()
        self.save_fig("07_rating_by_city.png")

    def plot_cost_by_rating(self, df: pd.DataFrame) -> None:
        """Plot average cost vs rating."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.boxplot(data=df, x="Price range", y="Aggregate rating", ax=axes[0],
                    palette="Set2")
        axes[0].set_title("Rating by Price Range")
        axes[0].set_xlabel("Price Range")

        sns.violinplot(data=df, x="Price range", y="Average Cost for two", ax=axes[1],
                       palette="Set3", inner="quartile")
        axes[1].set_title("Cost Distribution by Price Range")
        axes[1].set_xlabel("Price Range")

        plt.suptitle("Price vs Rating Analysis", fontsize=16, y=1.02)
        plt.tight_layout()
        self.save_fig("08_cost_by_rating.png")

    def plot_missing_values(self, df: pd.DataFrame) -> None:
        """Plot missing value heatmap."""
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)

        if len(missing) == 0:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, "No Missing Values!", ha="center", va="center",
                    fontsize=16, transform=ax.transAxes)
            ax.set_title("Missing Values Check")
        else:
            fig, ax = plt.subplots(figsize=(10, 4))
            sns.heatmap(df[missing.index].isnull(), cbar=True, yticklabels=False,
                        cmap="YlOrRd", ax=ax)
            ax.set_title("Missing Values Heatmap")

        plt.tight_layout()
        self.save_fig("09_missing_values.png")

    # ── Correlation & Heatmaps ────────────────────────────────────────────

    def plot_correlation_heatmap(self, df: pd.DataFrame,
                                  columns: Optional[List[str]] = None) -> None:
        """Plot correlation heatmap for numeric features."""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
            exclude = {"Restaurant ID", "Country Code"}
            columns = [c for c in columns if c not in exclude]

        corr = df[columns].corr()

        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlBu_r",
                    center=0, square=True, linewidths=0.5, ax=ax,
                    cbar_kws={"shrink": 0.8})
        ax.set_title("Feature Correlation Heatmap")
        plt.tight_layout()
        self.save_fig("10_correlation_heatmap.png")

    def plot_pairplot(self, df: pd.DataFrame,
                       columns: Optional[List[str]] = None,
                       hue: Optional[str] = None) -> None:
        """Plot pairplot for selected features."""
        if columns is None:
            columns = ["Aggregate rating", "Votes", "Average Cost for two", "Price range"]
            columns = [c for c in columns if c in df.columns]

        subset = df[columns].dropna()
        if hue and hue in df.columns:
            subset[hue] = df.loc[subset.index, hue]

        g = sns.pairplot(subset, hue=hue, diag_kind="kde",
                         plot_kws={"alpha": 0.5, "s": 15}, palette="Set2")
        g.fig.suptitle("Pairwise Feature Relationships", y=1.02)
        self.save_fig("11_pairplot.png")

    # ── Model Evaluation Plots ────────────────────────────────────────────

    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray,
                        model_name: str = "Model") -> None:
        """Plot residual analysis."""
        residuals = y_true - y_pred

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].scatter(y_pred, residuals, alpha=0.4, color="#2196F3", edgecolors="white", s=20)
        axes[0].axhline(y=0, color="red", linestyle="--", linewidth=2)
        axes[0].set_xlabel("Predicted Values")
        axes[0].set_ylabel("Residuals")
        axes[0].set_title("Residuals vs Predicted")

        axes[1].hist(residuals, bins=40, color="#4CAF50", edgecolor="white", alpha=0.8)
        axes[1].axvline(0, color="red", linestyle="--", linewidth=2)
        axes[1].set_xlabel("Residual")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Residual Distribution")

        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[2])
        axes[2].set_title("Q-Q Plot")
        axes[2].get_lines()[0].set(markerfacecolor="#2196F3", markeredgecolor="white", markersize=4)
        axes[2].get_lines()[1].set(color="red", linewidth=2)

        plt.suptitle(f"Residual Analysis - {model_name}", fontsize=16, y=1.02)
        plt.tight_layout()
        self.save_fig(f"12_residuals_{model_name.lower().replace(' ', '_')}.png")

    def plot_prediction_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   model_name: str = "Model") -> None:
        """Plot prediction vs actual values."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].scatter(y_true, y_pred, alpha=0.4, color="#2196F3", edgecolors="white", s=20)
        mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        axes[0].plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect Prediction")
        axes[0].set_xlabel("Actual Rating")
        axes[0].set_ylabel("Predicted Rating")
        axes[0].set_title("Prediction vs Actual")
        axes[0].legend()

        errors = np.abs(y_true - y_pred)
        axes[1].hist(errors, bins=40, color="#FF9800", edgecolor="white", alpha=0.8)
        axes[1].axvline(errors.mean(), color="red", linestyle="--", linewidth=2,
                        label=f"Mean Error: {errors.mean():.3f}")
        axes[1].set_xlabel("Absolute Error")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Prediction Error Distribution")
        axes[1].legend()

        plt.suptitle(f"Model Performance - {model_name}", fontsize=16, y=1.02)
        plt.tight_layout()
        self.save_fig(f"13_pred_vs_actual_{model_name.lower().replace(' ', '_')}.png")

    def plot_feature_importance(self, feature_names: List[str],
                                 importances: np.ndarray,
                                 model_name: str = "Model",
                                 top_n: int = 20) -> None:
        """Plot feature importance."""
        indices = np.argsort(importances)[-top_n:]

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = sns.color_palette("viridis", len(indices))
        ax.barh(range(len(indices)), importances[indices], color=colors)
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel("Importance")
        ax.set_title(f"Top {top_n} Feature Importance - {model_name}")
        plt.tight_layout()
        self.save_fig(f"14_feature_importance_{model_name.lower().replace(' ', '_')}.png")

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: Optional[List[str]] = None,
                               model_name: str = "Model") -> None:
        """Plot confusion matrix."""
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix - {model_name}")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        self.save_fig(f"15_confusion_matrix_{model_name.lower().replace(' ', '_')}.png")

    def plot_model_comparison(self, results: dict, metric: str = "R²") -> None:
        """Plot model comparison bar chart."""
        models = list(results.keys())
        values = [results[m] for m in models]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = sns.color_palette("Set2", len(models))
        bars = ax.barh(models, values, color=colors)
        ax.set_xlabel(metric)
        ax.set_title(f"Model Comparison - {metric}")
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                    f" {val:.4f}", va="center", fontweight="bold")
        plt.tight_layout()
        self.save_fig(f"16_model_comparison_{metric.lower().replace('²', '2')}.png")

    def plot_pca_visualization(self, X_pca: np.ndarray, y: np.ndarray,
                                explained_variance: Optional[np.ndarray] = None,
                                title: str = "PCA Visualization") -> None:
        """Plot 2D PCA scatter."""
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis",
                             alpha=0.5, edgecolors="white", linewidth=0.3, s=15)
        plt.colorbar(scatter, ax=ax, label="Aggregate Rating")
        if explained_variance is not None:
            ax.set_xlabel(f"PC1 ({explained_variance[0]:.1%} variance)")
            ax.set_ylabel(f"PC2 ({explained_variance[1]:.1%} variance)")
        else:
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
        ax.set_title(title)
        plt.tight_layout()
        self.save_fig("17_pca_visualization.png")

    # ── Plotly Interactive Charts ───────────────────────────────────────────

    @staticmethod
    def plotly_rating_distribution(df: pd.DataFrame):
        """Interactive rating distribution with Plotly."""
        import plotly.express as px
        fig = px.histogram(
            df, x="Aggregate rating", nbins=30, color_discrete_sequence=["steelblue"],
            title="Rating Distribution", labels={"Aggregate rating": "Rating"},
        )
        fig.update_layout(bargap=0.05, template="plotly_white")
        return fig

    @staticmethod
    def plotly_top_cuisines(df: pd.DataFrame, top_n: int = 15):
        """Interactive top cuisines bar chart with Plotly."""
        import plotly.express as px
        cuisines = (
            df["Cuisines"].dropna().str.split(",").explode().str.strip()
            .value_counts().head(top_n).reset_index()
        )
        cuisines.columns = ["Cuisine", "Count"]
        fig = px.bar(
            cuisines, y="Cuisine", x="Count", orientation="h",
            color="Count", color_continuous_scale="viridis",
            title=f"Top {top_n} Cuisines",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"), template="plotly_white")
        return fig

    @staticmethod
    def plotly_city_ratings(df: pd.DataFrame, top_n: int = 10):
        """Interactive city average ratings with Plotly."""
        import plotly.express as px
        city_stats = (
            df.groupby("City")["Aggregate rating"].mean()
            .sort_values(ascending=False).head(top_n).reset_index()
        )
        city_stats.columns = ["City", "Avg Rating"]
        fig = px.bar(
            city_stats, x="City", y="Avg Rating", color="Avg Rating",
            color_continuous_scale="RdYlGn", title=f"Top {top_n} Cities by Avg Rating",
        )
        fig.update_layout(template="plotly_white")
        return fig

    @staticmethod
    def plotly_scatter_cost_vs_rating(df: pd.DataFrame):
        """Interactive cost vs rating scatter with Plotly."""
        import plotly.express as px
        sample = df.sample(min(2000, len(df)), random_state=42)
        fig = px.scatter(
            sample, x="Average Cost for two", y="Aggregate rating",
            color="Price range", size="Votes",
            hover_data=["Restaurant Name", "City", "Cuisines"],
            title="Cost vs Rating (bubble size = votes)",
            color_continuous_scale="Viridis",
        )
        fig.update_layout(template="plotly_white")
        return fig
