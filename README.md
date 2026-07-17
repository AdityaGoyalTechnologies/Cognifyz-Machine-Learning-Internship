# Cognifyz Machine Learning Internship

## Restaurant Analytics Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Project Overview

This project implements a comprehensive machine learning solution for restaurant data analysis as part of the **Cognifyz Machine Learning Internship**. The solution includes rating prediction, restaurant recommendation, cuisine classification, and geospatial analysis.

### Dataset

**Cognifyz Restaurant Dataset** (9,551 restaurants, 21 columns):

| Column | Description |
|--------|-------------|
| `Restaurant Name` | Restaurant name |
| `City` | City location (141 cities) |
| `Latitude` / `Longitude` | GPS coordinates |
| `Cuisines` | Food cuisines (145 unique types) |
| `Average Cost for two` | Cost for two people (INR) |
| `Aggregate rating` | Rating (0.0 - 4.9) |
| `Votes` | Number of votes |
| `Price range` | 1 (Budget) - 4 (Premium) |
| `Has Table booking` | Yes/No |
| `Has Online delivery` | Yes/No |

---

## Project Structure

```
Machine-Learning-Internship/
├── Dataset.csv                      # Source dataset
├── data/
│   └── Dataset.csv                  # Working copy
├── notebooks/
│   ├── task1_rating_prediction.ipynb
│   ├── task2_recommendation_system.ipynb
│   ├── task3_cuisine_classification.ipynb
│   ├── task4_location_analysis.ipynb
│   └── advanced_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Data loading & inspection
│   ├── preprocessing.py             # Cleaning & feature engineering
│   ├── visualization.py             # Professional visualizations
│   ├── models.py                    # ML model training
│   └── utils.py                     # Utility functions
├── models/
│   ├── best_rating_predictor.joblib
│   ├── best_cuisine_classifier.joblib
│   └── best_tuned_model.joblib
├── outputs/
│   ├── figures/                     # 30+ visualization PNGs
│   ├── maps/                        # 3 interactive HTML maps
│   ├── reports/                     # JSON result files
│   └── data/                        # Processed CSVs
├── app.py                           # Streamlit application
├── main.py                          # CLI entry point
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/Cognifyz-ML-Internship.git
cd Cognifyz-ML-Internship

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Run All Tasks
```bash
python main.py --task all
```

### Run Individual Tasks
```bash
python main.py --task 1    # Rating Prediction
python main.py --task 2    # Recommendation System
python main.py --task 3    # Cuisine Classification
python main.py --task 4    # Location Analysis
```

### Launch Streamlit Dashboard
```bash
python main.py --streamlit
```

### Run Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

---

## Task Results

### Task 1: Restaurant Rating Prediction

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 1.0934 | 1.3674 | 0.1785 |
| Decision Tree | 0.1120 | 0.2117 | 0.9803 |
| Random Forest | 0.0741 | 0.1328 | 0.9922 |
| Gradient Boosting | 0.1246 | 0.1836 | 0.9852 |
| **XGBoost** | **0.0756** | **0.1231** | **0.9933** |

**Best Model: XGBoost** (R² = 0.9933)

### Task 2: Restaurant Recommendation System

- **Approach:** TF-IDF Vectorization + Cosine Similarity
- **Features:** Cuisine, City, Price Range, Restaurant Name
- **TF-IDF Vocab Size:** 5,000 features
- **Successfully recommends** restaurants filtered by cuisine, city, and price range

### Task 3: Cuisine Classification

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Logistic Regression | 0.3337 | 0.1705 |
| **Random Forest** | **0.3747** | **0.3253** |
| XGBoost | 0.3798 | 0.3202 |

**Best Model: Random Forest** (Accuracy = 37.5%, weighted across 40+ cuisine classes)

### Task 4: Location-Based Analysis

- **9,052 restaurants** with valid GPS coordinates
- **3 interactive maps** generated (Folium)
- **5 geographic clusters** identified via KMeans
- City-wise rating and cost analysis completed
- Cuisine popularity mapped across top 5 cities

### Advanced Analysis

- **Cross-validation:** 5-fold CV confirms model stability
- **PCA:** 95% variance retained with reduced components
- **Feature Selection:** 3 methods agree on top features
- **Hyperparameter Tuning:** GridSearchCV for RF and GB
- **Tuned vs Untuned:** Measurable improvement documented

---

## Visualizations Generated

30+ professional visualizations including:
- Rating, price, and votes distributions
- Top cuisines and cities bar charts
- Service availability pie charts
- Correlation heatmap
- Feature importance plots
- Residual analysis
- Prediction vs Actual plots
- Confusion matrices
- PCA visualization
- Cluster analysis
- Cross-validation box plots

---

## Interactive Maps

1. `all_restaurants_map.html` - Marker cluster map of all restaurants
2. `restaurant_heatmap.html` - Density heat map
3. `cluster_map.html` - KMeans cluster visualization

---

## Technical Stack

- **Python 3.11+**
- **pandas, numpy** - Data manipulation
- **scikit-learn** - Machine learning
- **xgboost** - Gradient boosting
- **matplotlib, seaborn** - Visualization
- **folium** - Interactive maps
- **streamlit** - Web application
- **joblib** - Model persistence

---

## Key Findings

1. **Tree-based models** (XGBoost, Random Forest) dramatically outperform Linear Regression for rating prediction
2. **Votes and cost** are the most important features for predicting restaurant ratings
3. **Class imbalance** in cuisines makes multi-class classification challenging (~40% accuracy is reasonable for 40+ classes)
4. **Geographic clustering** reveals distinct restaurant segments based on location, rating, and cost
5. **Hyperparameter tuning** provides measurable improvement over default parameters

---

## Future Improvements

1. Deep learning models (Neural Networks) for better accuracy
2. NLP-based sentiment analysis of restaurant reviews
3. Collaborative filtering for recommendations
4. Real-time data integration via APIs
5. Advanced feature engineering from text data
6. A/B testing framework for model comparison

---

*Project completed as part of Cognifyz Machine Learning Internship*
