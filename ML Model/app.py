"""
Travel Platform - Hotel Recommendation & Insights App
------------------------------------------------------
Streamlit UI that serves the Popularity-Based hotel recommender (selected as the
final model in Hotel_Recommendation_Model.ipynb) and shows supporting travel
insights derived from the Flights and Hotels datasets.

Run locally with:
    streamlit run app.py

Expects (relative to this script's own location, not the current working directory):
    saved model and requirements/hotel_popularity_ranking.pkl
    saved model and requirements/hotel_interaction_matrix.pkl
    saved model and requirements/hotel_similarity_matrix.pkl
    ../EDA/hotels_eda_Modified_data.csv
    ../EDA/flights_eda_Modified_data.csv
"""

import os
import pickle
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Travel Insights & Hotel Recommender", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved model and requirements")
EDA_DIR = os.path.join(BASE_DIR, "..", "EDA")


# ---------------------------------------------------------------------------
# Load model artifacts and data (cached so this only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODEL_DIR, "hotel_popularity_ranking.pkl"), "rb") as f:
        popularity = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "hotel_interaction_matrix.pkl"), "rb") as f:
        interaction = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "hotel_similarity_matrix.pkl"), "rb") as f:
        similarity = pickle.load(f)
    return popularity, interaction, similarity


@st.cache_data
def load_data():
    hotels = pd.read_csv(os.path.join(EDA_DIR, "hotels_eda_Modified_data.csv"))
    flights = pd.read_csv(os.path.join(EDA_DIR, "flights_eda_Modified_data.csv"))
    hotels["date"] = pd.to_datetime(hotels["date"])
    flights["date"] = pd.to_datetime(flights["date"])
    return hotels, flights


popularity, interaction, similarity = load_artifacts()
hotels_df, flights_df = load_data()
hotel_city_map = hotels_df[["name", "place"]].drop_duplicates().set_index("name")["place"]


# ---------------------------------------------------------------------------
# Recommendation logic (Popularity-Based -- the model selected in the notebook)
# ---------------------------------------------------------------------------
def recommend_hotels(user_code, n=3):
    """Popularity-based recommendation: same top-N hotels for every user,
    excluding any the user has already stayed at -- unless they've already
    stayed at every hotel, in which case fall back to showing the overall
    top hotels anyway (better than showing nothing)."""
    if user_code in interaction.index:
        visited = interaction.loc[user_code]
        visited = visited[visited > 0].index.tolist()
    else:
        visited = []
    ranked = popularity.drop(labels=[h for h in visited if h in popularity.index], errors="ignore")
    if ranked.empty:
        # User has already stayed at every hotel -- fall back to overall popularity
        return popularity.head(n)
    return ranked.head(n)


# ---------------------------------------------------------------------------
# Sidebar - user selection
# ---------------------------------------------------------------------------
st.sidebar.title("Traveller Lookup")
known_users = sorted(interaction.index.tolist())
user_choice = st.sidebar.selectbox(
    "Select a user code (or choose 'New / Cold-start user')",
    options=["New / Cold-start user"] + known_users,
)
top_n = st.sidebar.slider("Number of hotel recommendations", min_value=1, max_value=5, value=3)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Recommendations are served by the **Popularity-Based** model -- selected because it "
    "outperformed Collaborative Filtering and Hybrid blends in offline evaluation "
    "(Precision@3 ~0.345 vs ~0.28-0.29). See the modeling notebook for details."
)


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("Travel Platform - Hotel Recommendations & Insights")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Recommended Hotels")
    if user_choice == "New / Cold-start user":
        st.info("No booking history available -- showing the most popular hotels overall.")
        recs = recommend_hotels(user_code=None, n=top_n)
    else:
        st.success(f"Showing recommendations for user code **{user_choice}**.")
        recs = recommend_hotels(user_code=user_choice, n=top_n)

    rec_df = recs.reset_index()
    rec_df.columns = ["Hotel", "Historical Bookings"]
    rec_df["City"] = rec_df["Hotel"].map(hotel_city_map)
    st.dataframe(rec_df, hide_index=True, use_container_width=True)

with col2:
    st.subheader("This User's Booking History")
    if user_choice != "New / Cold-start user" and user_choice in hotels_df["userCode"].values:
        history = hotels_df[hotels_df["userCode"] == user_choice][
            ["name", "place", "days", "price", "total", "date"]
        ].sort_values("date", ascending=False)
        history.columns = ["Hotel", "City", "Nights", "Price/Night", "Total Paid", "Date"]
        st.dataframe(history, hide_index=True, use_container_width=True)
    else:
        st.info("No prior booking history for this user.")

st.markdown("---")

# ---------------------------------------------------------------------------
# Insights & visualizations
# ---------------------------------------------------------------------------
st.header("Travel Insights")

tab1, tab2, tab3 = st.tabs(["Hotel Popularity", "Hotel Similarity", "Flight & Hotel Overview"])

with tab1:
    st.subheader("Overall Hotel Popularity")
    pop_chart_df = popularity.reset_index()
    pop_chart_df.columns = ["Hotel", "Bookings"]
    fig = px.bar(pop_chart_df, x="Hotel", y="Bookings", color="Bookings",
                 color_continuous_scale="viridis", title="Bookings per Hotel (Training Data)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Booking share is fairly even across all 9 hotels (~8-13% each), which is why a "
        "simple popularity ranking performs competitively -- there's no single hotel that "
        "dominates, but also no strong personal-preference pattern for a fancier model to exploit."
    )

with tab2:
    st.subheader("Hotel-to-Hotel Similarity (Co-booking Patterns)")
    fig2 = px.imshow(similarity, text_auto=".2f", color_continuous_scale="RdBu_r",
                      title="Cosine Similarity Between Hotels")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption(
        "Similarities cluster tightly in a narrow, uniformly high band -- a sign that hotel "
        "choice doesn't cluster into strong preference groups in this dataset."
    )

with tab3:
    st.subheader("Flight Price by Class")
    flight_price_chart = flights_df.groupby("flightType")["price"].mean().reset_index()
    fig3 = px.bar(flight_price_chart, x="flightType", y="price", color="flightType",
                  title="Average Flight Price by Class")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Hotel Price by City")
    hotel_price_chart = hotels_df.groupby("place")["price"].mean().reset_index().sort_values("price")
    fig4 = px.bar(hotel_price_chart, x="place", y="price", color="price",
                  color_continuous_scale="Tealgrn", title="Average Nightly Hotel Price by City")
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("---")
st.caption(
    "Model: Popularity-Based Hotel Recommender | Data: Flights, Hotels, Users (travel platform capstone) | "
    "Built with Streamlit"
)