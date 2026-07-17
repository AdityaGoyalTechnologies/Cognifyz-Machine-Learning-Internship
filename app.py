"""
Cognifyz Restaurant Analytics - Streamlit Application
=====================================================
Interactive dashboard for restaurant data analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.models import ModelTrainer

st.set_page_config(page_title="Cognifyz Restaurant Analytics", page_icon="🍽️", layout="wide")

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "reports")


@st.cache_data
def load_data():
    """Load and cache dataset."""
    loader = DataLoader()
    return loader.load_data()


@st.cache_resource
def load_rating_model():
    """Load the saved rating prediction model."""
    path = os.path.join(MODELS_DIR, "best_rating_predictor.joblib")
    if os.path.exists(path):
        return joblib.load(path)
    return None


def build_prediction_features(votes, cost, online, table_book, price_range):
    """Build feature vector matching the trained model's expected input."""
    is_rated = 1 if votes > 0 else 0
    vote_log = np.log1p(votes)
    cost_log = np.log1p(cost)
    popularity_score = votes * 0.0
    vote_median = 31.0
    is_popular = 1 if votes > vote_median else 0

    model = load_rating_model()
    rid_feature = model.feature_names_in_[0] if model is not None else "Restaurant ID"

    return pd.DataFrame([{
        rid_feature: 0,
        "Longitude": 77.1025,
        "Latitude": 28.7041,
        "Average Cost for two": cost,
        "Has Table booking": 1 if table_book else 0,
        "Has Online delivery": 1 if online else 0,
        "Is delivering now": 0,
        "Switch to order menu": 0,
        "Price range": price_range,
        "Votes": votes,
        "cuisine_count": 1,
        "cost_log": cost_log,
        "is_rated": is_rated,
        "vote_log": vote_log,
        "popularity_score": popularity_score,
        "is_popular": is_popular,
        "geo_cluster": 0,
    }])


def main():
    """Main Streamlit app."""
    st.sidebar.title("🍽️ Navigation")
    page = st.sidebar.radio("Go to", [
        "🏠 Home", "📊 Data Explorer", "⭐ Rating Prediction",
        "🎯 Recommendations", "🍛 Cuisine Info", "🗺️ Maps", "📈 Metrics"
    ])

    df = load_data()

    if page == "🏠 Home":
        home_page(df)
    elif page == "📊 Data Explorer":
        explorer_page(df)
    elif page == "⭐ Rating Prediction":
        prediction_page(df)
    elif page == "🎯 Recommendations":
        recommendation_page(df)
    elif page == "🍛 Cuisine Info":
        cuisine_page(df)
    elif page == "🗺️ Maps":
        maps_page(df)
    elif page == "📈 Metrics":
        metrics_page()


def home_page(df):
    st.title("🍽️ Cognifyz Restaurant Analytics")
    st.markdown("---")
    st.markdown("""
    **Comprehensive restaurant analysis using Machine Learning**

    - ⭐ **Rating Prediction** - Predict restaurant ratings
    - 🎯 **Recommendations** - Get personalized suggestions
    - 🍛 **Cuisine Classification** - Identify cuisine types
    - 🗺️ **Location Analysis** - Explore geographic patterns
    """)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Restaurants", f"{len(df):,}")
    c2.metric("Cities", df['City'].nunique())
    c3.metric("Avg Rating", f"{df['Aggregate rating'].mean():.2f}")
    c4.metric("Total Votes", f"{df['Votes'].sum():,}")


def explorer_page(df):
    st.title("📊 Data Explorer")
    st.dataframe(df.head(100), use_container_width=True)
    st.download_button("Download Data (CSV)", df.to_csv(index=False), "restaurant_data.csv", "text/csv")

    st.subheader("Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    import matplotlib.pyplot as plt

    viz = st.selectbox("Visualization", [
        "Rating Distribution", "Price Range", "Top Cuisines", "Top Cities"
    ])
    fig, ax = plt.subplots(figsize=(10, 5))
    if viz == "Rating Distribution":
        df['Aggregate rating'].hist(bins=30, ax=ax, color='steelblue', edgecolor='white')
        ax.set_title("Rating Distribution")
    elif viz == "Price Range":
        df['Price range'].value_counts().sort_index().plot(kind='bar', ax=ax, color='forestgreen')
        ax.set_title("Price Range Distribution")
    elif viz == "Top Cuisines":
        cuisines = df['Cuisines'].dropna().str.split(',').explode().str.strip().value_counts().head(10)
        cuisines.plot(kind='barh', ax=ax, color='coral')
        ax.set_title("Top 10 Cuisines")
    elif viz == "Top Cities":
        df['City'].value_counts().head(10).plot(kind='barh', ax=ax, color='mediumpurple')
        ax.set_title("Top 10 Cities")
    plt.tight_layout()
    st.pyplot(fig)


def prediction_page(df):
    st.title("⭐ Rating Prediction")
    model = load_rating_model()

    if model is None:
        st.warning("Model file not found. Run `python main.py --task all` first to train models.")
        st.info("Falling back to heuristic estimation.")
        use_model = False
    else:
        use_model = True
        st.success("XGBoost rating model loaded successfully.")

    c1, c2 = st.columns(2)
    with c1:
        votes = st.number_input("Votes", 0, 10000, 100)
        cost = st.number_input("Cost for Two (INR)", 50, 50000, 500)
        online = st.selectbox("Online Order", ["Yes", "No"])
    with c2:
        table = st.selectbox("Table Booking", ["Yes", "No"])
        price = st.selectbox("Price Range", [1, 2, 3, 4])

    if st.button("Predict Rating", type="primary"):
        if use_model:
            X = build_prediction_features(votes, cost, online == "Yes", table == "Yes", price)
            pred = float(model.predict(X)[0])
            pred = min(4.9, max(0.0, pred))
        else:
            pred = 3.0 + (votes / 5000) + (cost / 10000) + (0.2 if online == "Yes" else 0) + (0.1 if table == "Yes" else 0) + (price * 0.1)
            pred = min(4.9, max(0.0, pred))

        st.success(f"**Predicted Rating: {pred:.2f}/5.0**")
        cat = "Excellent" if pred >= 4.0 else "Very Good" if pred >= 3.5 else "Good" if pred >= 3.0 else "Average" if pred >= 2.0 else "Poor"
        st.info(f"Category: **{cat}**")


def recommendation_page(df):
    st.title("🎯 Restaurant Recommendations")
    c1, c2, c3 = st.columns(3)
    with c1:
        cuisine_opts = ["Any"] + sorted(df['Cuisines'].dropna().str.split(',').explode().str.strip().unique().tolist()[:20])
        cuisine = st.selectbox("Cuisine", cuisine_opts)
    with c2:
        city_opts = ["Any"] + sorted(df['City'].unique().tolist()[:20])
        city = st.selectbox("City", city_opts)
    with c3:
        pr = st.selectbox("Price Range", ["Any", "1", "2", "3", "4"])
        top_n = st.number_input("Show", 1, 20, 5)

    if st.button("Find Restaurants", type="primary"):
        recs = df.copy()
        if cuisine != "Any":
            recs = recs[recs['Cuisines'].str.contains(cuisine, case=False, na=False)]
        if city != "Any":
            recs = recs[recs['City'] == city]
        if pr != "Any":
            recs = recs[recs['Price range'] == int(pr)]

        recs = recs.sort_values('Aggregate rating', ascending=False).head(top_n)
        if len(recs) > 0:
            st.dataframe(recs[['Restaurant Name', 'City', 'Cuisines', 'Aggregate rating',
                               'Votes', 'Average Cost for two', 'Price range']],
                        use_container_width=True)
        else:
            st.warning("No restaurants found. Try different filters.")


def cuisine_page(df):
    st.title("🍛 Cuisine Information")
    df_c = df.copy()
    df_c['primary_cuisine'] = df_c['Cuisines'].apply(
        lambda x: str(x).split(',')[0].strip() if pd.notna(x) else 'Other'
    )
    top_cuisines = df_c['primary_cuisine'].value_counts().head(10)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    top_cuisines.plot(kind='bar', ax=ax, color='viridis')
    ax.set_title("Top 10 Cuisines")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig)

    selected = st.selectbox("Select Cuisine", top_cuisines.index.tolist())
    if selected:
        c_data = df_c[df_c['primary_cuisine'] == selected]
        st.write(f"**{selected}**: {len(c_data)} restaurants, Avg Rating: {c_data['Aggregate rating'].mean():.2f}")


def maps_page(df):
    st.title("🗺️ Restaurant Map")
    import folium
    from folium.plugins import HeatMap, MarkerCluster
    from streamlit_folium import folium_static

    valid_geo = df[(df["Latitude"] != 0) & (df["Longitude"] != 0)].copy()
    valid_geo = valid_geo[
        valid_geo["Latitude"].between(-90, 90) & valid_geo["Longitude"].between(-180, 180)
    ]

    if valid_geo.empty:
        st.warning("No restaurants with valid coordinates found.")
        return

    city_filter = st.selectbox("Filter by City", ["All"] + sorted(valid_geo["City"].unique().tolist()))
    if city_filter != "All":
        valid_geo = valid_geo[valid_geo["City"] == city_filter]

    st.write(f"Showing {len(valid_geo):,} restaurants")

    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5)
    cluster = MarkerCluster().add_to(m)

    for _, row in valid_geo.head(500).iterrows():
        color = "green" if row["Aggregate rating"] >= 4.0 else "orange" if row["Aggregate rating"] >= 2.5 else "red"
        popup_html = (
            f"<b>{row['Restaurant Name']}</b><br>"
            f"Cuisines: {row.get('Cuisines', 'N/A')}<br>"
            f"Rating: {row['Aggregate rating']}/5<br>"
            f"Cost: {row['Average Cost for two']}<br>"
            f"Votes: {row['Votes']}"
        )
        folium.Marker(
            [row["Latitude"], row["Longitude"]],
            popup=folium.Popup(popup_html, max_width=300),
            icon=folium.Icon(color=color, icon="cutlery", prefix="fa"),
        ).add_to(cluster)

    folium_static(m, width=900, height=600)

    map_path = os.path.join(os.path.dirname(__file__), "outputs", "maps", "all_restaurants_map.html")
    if os.path.exists(map_path):
        with open(map_path) as f:
            st.download_button("Download Full Map (HTML)", f.read(), "restaurants_map.html", "text/html")


def metrics_page():
    st.title("📈 Model Metrics")
    import json

    for task_file, title in [
        ('task1_results.json', 'Task 1: Rating Prediction'),
        ('task3_results.json', 'Task 3: Cuisine Classification'),
        ('advanced_results.json', 'Advanced Analysis'),
    ]:
        path = os.path.join(REPORTS_DIR, task_file)
        if os.path.exists(path):
            st.subheader(title)
            try:
                with open(path) as f:
                    data = json.load(f)
                if isinstance(data, dict) and any(isinstance(v, dict) for v in data.values()):
                    st.dataframe(pd.DataFrame(data).T, use_container_width=True)
                else:
                    st.json(data)
            except Exception as e:
                st.error(f"Error loading {task_file}: {e}")
        else:
            st.subheader(title)
            st.caption(f"Report not found. Run the corresponding notebook or task first.")


if __name__ == "__main__":
    main()
