import streamlit as st
import pandas as pd
import re
import numpy as np

from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN
from sklearn.metrics.pairwise import cosine_similarity

import google.generativeai as genai

# =========================
# CONFIGURATION PAGE
# =========================

st.set_page_config(
    page_title="ReviewMind",
    layout="wide"
)

st.title("🧠 ReviewMind")
st.subheader("AI-Powered Customer Review Intelligence Platform")

# =========================
# GEMINI CONFIG
# =========================

GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

genai.configure(api_key=GEMINI_API_KEY)

gemini_model = genai.GenerativeModel("gemini-2.5-flash")

# =========================
# FUNCTIONS
# =========================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text


def create_embeddings(texts, model):
    return model.encode(texts)


def cluster_reviews(embeddings):
    clusterer = HDBSCAN(
        min_cluster_size=5,
        metric='euclidean'
    )

    labels = clusterer.fit_predict(embeddings)

    return labels


def get_cluster_examples(reviews, labels):
    clusters = {}

    for review, label in zip(reviews, labels):

        if label == -1:
            continue

        if label not in clusters:
            clusters[label] = []

        clusters[label].append(review)

    return clusters


def generate_cluster_analysis(cluster_reviews):

    examples = "\n".join(cluster_reviews[:5])

    prompt = f"""
    You are a marketing analyst.

    Analyze these customer reviews.

    Reviews:
    {examples}

    Give:
    1. A short cluster name
    2. Main issue or topic
    3. Business insight
    4. Recommendation

    Keep it concise.
    """

    response = gemini_model.generate_content(prompt)

    return response.text


def semantic_search(query, reviews, embeddings, model):

    query_embedding = model.encode([query])

    similarities = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    best_indices = np.argsort(similarities)[::-1][:5]

    results = []

    for idx in best_indices:
        results.append({
            "review": reviews[idx],
            "score": similarities[idx]
        })

    return results


# =========================
# MODEL
# =========================

model = SentenceTransformer('all-MiniLM-L6-v2')

# =========================
# FILE UPLOAD
# =========================

upload = st.file_uploader(
    "📂 Upload your CSV dataset",
    type=["csv"]
)

# =========================
# MAIN PIPELINE
# =========================

if upload:

    df = pd.read_csv(upload)

    st.write("### Dataset Preview")
    st.dataframe(df.head())

    # Column selection
    selected_column = st.selectbox(
        "Choose review column",
        df.columns
    )

    # Extract reviews
    reviews = df[selected_column].dropna().astype(str).tolist()

    st.success(f"{len(reviews)} reviews loaded.")

    # =========================
    # CLEANING
    # =========================

    cleaned_reviews = [clean_text(r) for r in reviews]

    # =========================
    # EMBEDDINGS
    # =========================

    with st.spinner("Generating embeddings..."):

        embeddings = create_embeddings(
            cleaned_reviews,
            model
        )

    st.success("Embeddings generated.")

    # =========================
    # CLUSTERING
    # =========================

    with st.spinner("Clustering reviews..."):

        labels = cluster_reviews(embeddings)

    st.success("Clustering completed.")

    # =========================
    # CLUSTERS
    # =========================

    clusters = get_cluster_examples(
        reviews,
        labels
    )

    st.write("## 📊 Detected Clusters")

    for cluster_id, cluster_data in clusters.items():

        st.write(f"### Cluster {cluster_id}")

        st.write("#### Sample Reviews")

        for review in cluster_data[:3]:
            st.write(f"- {review}")

        # =========================
        # LLM ANALYSIS
        # =========================

        with st.spinner("Generating AI insight..."):

            analysis = generate_cluster_analysis(
                cluster_data
            )

        st.write("#### 🤖 AI Analysis")
        st.write(analysis)

        st.divider()

    # =========================
    # SEMANTIC SEARCH
    # =========================

    st.write("## 🔎 Semantic Search")

    query = st.text_input(
        "Search customer opinions"
    )

    if query:

        results = semantic_search(
            query,
            reviews,
            embeddings,
            model
        )

        st.write("### Top Matching Reviews")

        for result in results:

            st.write(
                f"**Score:** {result['score']:.2f}"
            )

            st.write(result["review"])

            st.divider()
