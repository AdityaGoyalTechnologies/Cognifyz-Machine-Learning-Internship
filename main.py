"""
Cognifyz Machine Learning Internship - Main Entry Point
=======================================================
Run all tasks or individual tasks from the command line.
"""

import argparse
import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.visualization import Visualizer
from src.models import ModelTrainer
from src.utils import Utils


def run_task1() -> None:
    """Task 1: Restaurant Rating Prediction."""
    print("=" * 60)
    print("  Task 1: Restaurant Rating Prediction")
    print("=" * 60)

    loader = DataLoader()
    df = loader.load_data()
    preprocessor = DataPreprocessor(df)
    df_clean = preprocessor.full_clean()
    df_feat = preprocessor.engineer_all_features()

    exclude = ['Restaurant ID', 'Restaurant Name', 'Country Code', 'Address',
               'Locality', 'Locality Verbose', 'Currency', 'Rating color',
               'Rating text', 'Aggregate rating', 'Cuisines', 'cost_category',
               'rating_category']
    feature_cols = [c for c in df_feat.columns if c not in exclude]
    feature_cols = [c for c in feature_cols
                    if df_feat[c].dtype in ['int64', 'float64', 'int32', 'float32', 'uint8']]

    df_model = df_feat[feature_cols + ['Aggregate rating']].dropna()
    X = df_model[feature_cols]
    y = df_model['Aggregate rating']

    trainer = ModelTrainer()
    results = trainer.train_regression_models(X, y)

    for name, res in results.items():
        print(f"\n{name}:")
        print(f"  MAE:  {res['MAE']:.4f}")
        print(f"  RMSE: {res['RMSE']:.4f}")
        print(f"  R²:   {res['R2']:.4f}")

    best_name = max(results, key=lambda k: results[k]['R2'])
    trainer.save_model(results[best_name]['model'], 'best_rating_predictor.joblib')
    print(f"\nBest: {best_name} (R² = {results[best_name]['R2']:.4f})")
    print("Task 1 Complete!")


def run_task2() -> None:
    """Task 2: Restaurant Recommendation System."""
    print("=" * 60)
    print("  Task 2: Restaurant Recommendation System")
    print("=" * 60)

    loader = DataLoader()
    df = loader.load_data()
    preprocessor = DataPreprocessor(df)
    df_clean = preprocessor.full_clean()
    df_rec = df_clean.dropna(subset=['Cuisines']).copy()

    trainer = ModelTrainer()
    recommender = trainer.build_recommender(df_rec)

    city = df_rec['City'].value_counts().index[0]
    cuisine = df_rec['Cuisines'].str.split(',').str[0].mode().iloc[0]

    recs = trainer.recommend_restaurants(recommender, cuisine, city, '2', top_n=5)
    print(f"\nTop 5 {cuisine} restaurants in {city}:")
    print(recs[['Restaurant Name', 'Aggregate rating', 'Votes']].to_string())
    print("\nTask 2 Complete!")


def run_task3() -> None:
    """Task 3: Cuisine Classification."""
    print("=" * 60)
    print("  Task 3: Cuisine Classification")
    print("=" * 60)

    loader = DataLoader()
    df = loader.load_data()
    preprocessor = DataPreprocessor(df)
    df_clean = preprocessor.full_clean()

    df_class = df_clean.copy()
    df_class['primary_cuisine'] = df_class['Cuisines'].apply(
        lambda x: str(x).strip().split(',')[0].strip() if pd.notna(x) else 'Other'
    )
    df_class = df_class[df_class['primary_cuisine'] != 'Other']
    cuisine_counts = df_class['primary_cuisine'].value_counts()
    valid = cuisine_counts[cuisine_counts >= 50].index
    df_class = df_class[df_class['primary_cuisine'].isin(valid)]

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    df_class['cuisine_encoded'] = le.fit_transform(df_class['primary_cuisine'])

    exclude = ['Restaurant ID', 'Restaurant Name', 'Country Code', 'Address',
               'Locality', 'Locality Verbose', 'Currency', 'Rating color',
               'Rating text', 'Cuisines', 'primary_cuisine', 'cost_category',
               'rating_category', 'cuisine_encoded']
    feature_cols = [c for c in df_class.columns if c not in exclude]
    feature_cols = [c for c in feature_cols
                    if df_class[c].dtype in ['int64', 'float64', 'int32', 'float32', 'uint8']]

    df_model = df_class[feature_cols + ['cuisine_encoded']].dropna()
    X = df_model[feature_cols]
    y = df_model['cuisine_encoded']

    trainer = ModelTrainer()
    results = trainer.train_classification_models(X, y)

    for name, res in results.items():
        print(f"\n{name}:")
        print(f"  Accuracy:  {res['Accuracy']:.4f}")
        print(f"  F1 Score:  {res['F1 Score']:.4f}")

    best_name = max(results, key=lambda k: results[k]['F1 Score'])
    trainer.save_model(results[best_name]['model'], 'best_cuisine_classifier.joblib')
    print(f"\nBest: {best_name}")
    print("Task 3 Complete!")


def run_task4() -> None:
    """Task 4: Location-Based Analysis."""
    print("=" * 60)
    print("  Task 4: Location-Based Analysis")
    print("=" * 60)

    loader = DataLoader()
    df = loader.load_data()
    preprocessor = DataPreprocessor(df)
    df_clean = preprocessor.full_clean()

    valid = df_clean[(df_clean['Latitude'] != 0) & (df_clean['Longitude'] != 0)]
    print(f"With valid coordinates: {len(valid)}")

    city_stats = df_clean.groupby('City').agg(
        avg_rating=('Aggregate rating', 'mean'),
        count=('Aggregate rating', 'count'),
    ).query("count >= 10").sort_values('avg_rating', ascending=False)
    print(f"\nTop 10 cities by rating:")
    print(city_stats.head(10).to_string())

    # KMeans clustering
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    cluster_data = valid[['Latitude', 'Longitude', 'Aggregate rating', 'Votes',
                          'Average Cost for two']].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_data)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    cluster_data['cluster'] = kmeans.fit_predict(X_scaled)
    print(f"\nCluster stats:")
    print(cluster_data.groupby('cluster').mean().round(2).to_string())

    print("\nTask 4 Complete!")


def run_all() -> None:
    """Run all tasks sequentially."""
    print("=" * 60)
    print("  Cognifyz ML Internship - Complete Pipeline")
    print("=" * 60)
    run_task1()
    print("\n" + "-" * 60 + "\n")
    run_task2()
    print("\n" + "-" * 60 + "\n")
    run_task3()
    print("\n" + "-" * 60 + "\n")
    run_task4()
    print("\n" + "=" * 60)
    print("  All Tasks Complete!")
    print("=" * 60)


def main() -> None:
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(description="Cognifyz ML Internship")
    parser.add_argument("--task", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--streamlit", action="store_true")
    args = parser.parse_args()

    if args.streamlit:
        os.system("streamlit run app.py")
        return

    actions = {"1": run_task1, "2": run_task2, "3": run_task3, "4": run_task4}
    if args.task == "all":
        run_all()
    else:
        actions[args.task]()


if __name__ == "__main__":
    main()
