"""
Model Training Module
=====================
Handles training, evaluation, comparison, and tuning of ML models.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import joblib
import os
import logging

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train, evaluate, and save machine learning models."""

    def __init__(self, output_dir: Optional[str] = None) -> None:
        """Initialize with output directory.

        Args:
            output_dir: Directory for saving models.
        """
        if output_dir is None:
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.output_dir = os.path.join(base, "models")
        else:
            self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    # ── Regression ────────────────────────────────────────────────────────

    def train_regression_models(
        self, X: pd.DataFrame, y: pd.Series,
        test_size: float = 0.2, random_state: int = 42
    ) -> Dict[str, Any]:
        """Train and evaluate multiple regression models.

        Args:
            X: Feature matrix.
            y: Target vector (Aggregate rating).
            test_size: Test split proportion.
            random_state: Random seed.

        Returns:
            Dictionary with per-model results including metrics and predictions.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=random_state),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=random_state),
        }

        try:
            from xgboost import XGBRegressor
            models["XGBoost"] = XGBRegressor(
                n_estimators=200, random_state=random_state,
                verbosity=0, learning_rate=0.1
            )
        except ImportError:
            logger.warning("XGBoost not installed, skipping.")

        results = {}
        for name, model in models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            results[name] = {
                "model": model,
                "predictions": y_pred,
                "MAE": mean_absolute_error(y_test, y_pred),
                "MSE": mean_squared_error(y_test, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
                "R2": r2_score(y_test, y_pred),
                "X_train": X_train, "X_test": X_test,
                "y_train": y_train, "y_test": y_test,
            }

            if hasattr(model, "feature_importances_"):
                results[name]["feature_importance"] = model.feature_importances_
            elif hasattr(model, "coef_"):
                results[name]["feature_importance"] = np.abs(model.coef_)

        return results

    # ── Classification ────────────────────────────────────────────────────

    def train_classification_models(
        self, X: pd.DataFrame, y: pd.Series,
        test_size: float = 0.2, random_state: int = 42
    ) -> Dict[str, Any]:
        """Train and evaluate multiple classification models.

        Args:
            X: Feature matrix.
            y: Target vector (cuisine labels).
            test_size: Test split proportion.
            random_state: Random seed.

        Returns:
            Dictionary with per-model results.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        n_classes = len(np.unique(y))
        average = "binary" if n_classes == 2 else "weighted"

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, random_state=random_state
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
        }

        try:
            from xgboost import XGBClassifier
            models["XGBoost"] = XGBClassifier(
                n_estimators=200, random_state=random_state, verbosity=0,
                use_label_encoder=False, eval_metric="mlogloss",
                learning_rate=0.1
            )
        except ImportError:
            logger.warning("XGBoost not installed, skipping.")

        results = {}
        for name, model in models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            results[name] = {
                "model": model,
                "predictions": y_pred,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, average=average, zero_division=0),
                "Recall": recall_score(y_test, y_pred, average=average, zero_division=0),
                "F1 Score": f1_score(y_test, y_pred, average=average, zero_division=0),
                "Classification Report": classification_report(y_test, y_pred, zero_division=0),
                "Confusion Matrix": confusion_matrix(y_test, y_pred),
                "X_train": X_train, "X_test": X_test,
                "y_train": y_train, "y_test": y_test,
            }

            if hasattr(model, "feature_importances_"):
                results[name]["feature_importance"] = model.feature_importances_

        return results

    # ── Hyperparameter Tuning ─────────────────────────────────────────────

    def tune_random_forest(
        self, X: pd.DataFrame, y: pd.Series,
        task: str = "regression", random_state: int = 42
    ) -> Dict[str, Any]:
        """Tune Random Forest using GridSearchCV.

        Args:
            X: Feature matrix.
            y: Target vector.
            task: 'regression' or 'classification'.
            random_state: Random seed.

        Returns:
            Dictionary with best model, params, and score.
        """
        if task == "regression":
            model = RandomForestRegressor(random_state=random_state, n_jobs=-1)
            param_grid = {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            }
            scoring = "r2"
        else:
            model = RandomForestClassifier(random_state=random_state, n_jobs=-1)
            param_grid = {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            }
            scoring = "accuracy"

        logger.info("Starting GridSearchCV for Random Forest...")
        grid = GridSearchCV(model, param_grid, cv=5, scoring=scoring, n_jobs=-1, verbose=0)
        grid.fit(X, y)

        logger.info(f"Best params: {grid.best_params_}")
        logger.info(f"Best CV score: {grid.best_score_:.4f}")

        return {
            "best_model": grid.best_estimator_,
            "best_params": grid.best_params_,
            "best_score": grid.best_score_,
            "cv_results": grid.cv_results_,
        }

    # ── Cross Validation ──────────────────────────────────────────────────

    def cross_validate_model(
        self, model, X: pd.DataFrame, y: pd.Series,
        cv: int = 5, scoring: str = "r2"
    ) -> Dict[str, Any]:
        """Perform cross-validation.

        Args:
            model: Sklearn estimator.
            X: Feature matrix.
            y: Target vector.
            cv: Number of folds.
            scoring: Scoring metric.

        Returns:
            Dictionary with mean, std, and per-fold scores.
        """
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        return {
            "mean_score": scores.mean(),
            "std_score": scores.std(),
            "scores": scores.tolist(),
        }

    # ── Recommendation System ─────────────────────────────────────────────

    def build_recommender(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Build content-based recommendation engine.

        Args:
            df: Cleaned restaurant DataFrame.

        Returns:
            Dictionary with TF-IDF matrix, cosine similarity, and vectorizer.
        """
        df_rec = df.copy()

        df_rec["combined_features"] = (
            df_rec.get("Cuisines", pd.Series([""] * len(df_rec))).fillna("") + " " +
            df_rec.get("City", pd.Series([""] * len(df_rec))).fillna("") + " " +
            df_rec.get("Price range", pd.Series([1] * len(df_rec))).astype(str) + " " +
            df_rec.get("Restaurant Name", pd.Series([""] * len(df_rec))).fillna("")
        ).str.lower()

        tfidf = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
        tfidf_matrix = tfidf.fit_transform(df_rec["combined_features"])
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

        return {
            "dataframe": df_rec,
            "tfidf_matrix": tfidf_matrix,
            "cosine_similarity": cosine_sim,
            "tfidf_vectorizer": tfidf,
        }

    def recommend_restaurants(
        self, recommender: Dict[str, Any], cuisine: str, city: str,
        price_range: str, top_n: int = 10
    ) -> pd.DataFrame:
        """Get restaurant recommendations.

        Args:
            recommender: Output from build_recommender.
            cuisine: Desired cuisine.
            city: Desired city.
            price_range: Price range string.
            top_n: Number of recommendations.

        Returns:
            DataFrame with ranked recommendations.
        """
        df = recommender["dataframe"]
        cosine_sim = recommender["cosine_similarity"]
        tfidf = recommender["tfidf_vectorizer"]

        query = f"{cuisine.lower()} {city.lower()} {price_range}"
        query_vec = tfidf.transform([query])
        tfidf_matrix = recommender["tfidf_matrix"]
        sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

        city_mask = df["City"].str.lower() == city.lower()
        cuisine_mask = df["Cuisines"].str.lower().str.contains(cuisine.lower(), na=False)
        filter_mask = city_mask & cuisine_mask

        if filter_mask.sum() == 0:
            filter_mask = city_mask

        filtered_idx = np.where(filter_mask)[0]
        scored = [(idx, sim_scores[idx]) for idx in filtered_idx]
        scored.sort(key=lambda x: x[1], reverse=True)

        top_idx = [s[0] for s in scored[:top_n]]
        top_scores = [s[1] for s in scored[:top_n]]

        result = df.iloc[top_idx][
            ["Restaurant Name", "City", "Cuisines", "Aggregate rating",
             "Votes", "Average Cost for two", "Price range"]
        ].copy()
        result["relevance_score"] = top_scores
        result["rank"] = range(1, len(result) + 1)
        result = result.set_index("rank")
        return result

    # ── PCA & Clustering ──────────────────────────────────────────────────

    def apply_pca(self, X: pd.DataFrame, n_components: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """Apply PCA for dimensionality reduction.

        Args:
            X: Feature matrix.
            n_components: Number of components.

        Returns:
            Tuple of (transformed_X, explained_variance_ratio).
        """
        pca = PCA(n_components=n_components, random_state=42)
        X_pca = pca.fit_transform(X)
        return X_pca, pca.explained_variance_ratio_

    def apply_kmeans(self, X: pd.DataFrame, n_clusters: int = 5) -> Tuple[np.ndarray, Any]:
        """Apply KMeans clustering.

        Args:
            X: Feature matrix.
            n_clusters: Number of clusters.

        Returns:
            Tuple of (labels, fitted KMeans model).
        """
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        return labels, kmeans

    # ── Persistence ───────────────────────────────────────────────────────

    def save_model(self, model: Any, filename: str) -> str:
        """Save model with joblib.

        Args:
            model: Trained model object.
            filename: Output filename.

        Returns:
            Full path to saved model.
        """
        path = os.path.join(self.output_dir, filename)
        joblib.dump(model, path)
        logger.info(f"Model saved: {path}")
        return path

    def load_model(self, filename: str) -> Any:
        """Load model with joblib.

        Args:
            filename: Model filename.

        Returns:
            Loaded model.
        """
        path = os.path.join(self.output_dir, filename)
        model = joblib.load(path)
        logger.info(f"Model loaded: {path}")
        return model
