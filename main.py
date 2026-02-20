import streamlit as st
import pandas as pd
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="AI Movie Recommendation System", layout="wide")

st.title("🎬 AI Movie Recommendation System")
st.write("Choose between a Random recommendation or an AI-based recommendation.")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("imdb_top_1000.csv")
    df = df[['Series_Title', 'Genre', 'Overview', 'IMDB_Rating']]
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df = load_data()

# -----------------------------
# Sentiment Analysis
# -----------------------------
def analyze_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# -----------------------------
# AI Recommendation Logic
# -----------------------------
@st.cache_data
def compute_similarity(dataframe):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(dataframe['Overview'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

cosine_sim = compute_similarity(df)
indices = pd.Series(df.index, index=df['Series_Title']).drop_duplicates()

# -----------------------------
# Sidebar Options
# -----------------------------
option = st.sidebar.radio(
    "Select Recommendation Type:",
    ("Random Recommendation", "AI-Based Recommendation")
)

# -----------------------------
# Random Recommendation
# -----------------------------
if option == "Random Recommendation":
    if st.button("Get Random Movie"):
        movie = df.sample(1).iloc[0]

        st.subheader(movie['Series_Title'])
        st.write("**Genre:**", movie['Genre'])
        st.write("**IMDB Rating:**", movie['IMDB_Rating'])
        st.write("**Overview:**", movie['Overview'])

        sentiment = analyze_sentiment(movie['Overview'])
        st.write("**Overview Sentiment:**", sentiment)

# -----------------------------
# AI-Based Recommendation
# -----------------------------
if option == "AI-Based Recommendation":

    selected_movie = st.selectbox(
        "Select a movie:",
        df['Series_Title'].values
    )

    if st.button("Recommend Similar Movies"):

        idx = indices[selected_movie]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:6]

        movie_indices = [i[0] for i in sim_scores]
        recommendations = df.iloc[movie_indices]

        st.subheader("Top 5 Similar Movies")

        for _, movie in recommendations.iterrows():
            st.markdown("---")
            st.write("###", movie['Series_Title'])
            st.write("**Genre:**", movie['Genre'])
            st.write("**IMDB Rating:**", movie['IMDB_Rating'])
            st.write("**Overview:**", movie['Overview'])

            sentiment = analyze_sentiment(movie['Overview'])
            st.write("**Overview Sentiment:**", sentiment)