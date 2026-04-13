import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.title("🎬 Movie Recommendation System")

# =========================
# SAMPLE DATASET
# =========================
df = pd.DataFrame({
    "user_id": [1,1,1,2,2,3,3,4,4,5],
    "movie": ["Inception","Titanic","Avatar","Inception","Avatar",
              "Titanic","Interstellar","Inception","Interstellar","Avatar"],
    "rating": [5,4,5,4,5,3,5,2,4,5]
})

# Encode
df["user_id"] = df["user_id"].astype("category").cat.codes
df["movie"] = df["movie"].astype("category").cat.codes

# =========================
# USER-ITEM MATRIX
# =========================
user_item = df.pivot_table(index="user_id", columns="movie", values="rating").fillna(0)

# =========================
# SIMILARITY
# =========================
user_sim = cosine_similarity(user_item)

# =========================
# PREDICTION
# =========================
pred = np.dot(user_sim, user_item)
pred_df = pd.DataFrame(pred, index=user_item.index, columns=user_item.columns)

# =========================
# RECOMMEND FUNCTION
# =========================
def recommend(user_id, n=3):
    scores = pred_df.loc[user_id]
    return scores.sort_values(ascending=False).head(n)

# =========================
# UI
# =========================
user = st.selectbox("Select User", user_item.index)

if st.button("Get Recommendations"):
    recs = recommend(user)
    st.write("### ⭐ Recommended Movies")
    st.write(recs)