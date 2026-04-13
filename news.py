import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="News Recommender")
st.title("📰 News Recommendation System")

# Dataset
df = pd.DataFrame({
    "user_id": [1,1,2,2,3,3,4,4,5,5],
    "article": ["AI News","Sports Update","AI News","Politics Today",
                "Health Tips","Sports Update","AI News","Health Tips",
                "Politics Today","AI News"],
    "category": ["Tech","Sports","Tech","Politics",
                 "Health","Sports","Tech","Health",
                 "Politics","Tech"],
    "rating": [5,4,5,3,4,5,3,4,5,4]
})

# Encode
df["user_id"] = df["user_id"].astype("category").cat.codes
df["article"] = df["article"].astype("category")

article_map = dict(enumerate(df["article"].cat.categories))
df["article"] = df["article"].cat.codes

# Matrix
user_item = df.pivot_table(index="user_id", columns="article", values="rating").fillna(0)

# Similarity
user_sim = cosine_similarity(user_item)

# Prediction
pred = np.dot(user_sim, user_item)
pred_df = pd.DataFrame(pred, index=user_item.index, columns=user_item.columns)

# Recommend
def recommend(user_id, n=3):
    scores = pred_df.loc[user_id]
    top = scores.sort_values(ascending=False).head(n)
    return [article_map[i] for i in top.index]

# UI
user = st.selectbox("Select User", user_item.index)

if st.button("📰 Get Recommendations"):
    recs = recommend(user)

    st.subheader("Top Articles")
    for r in recs:
        st.write("👉", r)

    st.bar_chart(pred_df.loc[user].sort_values(ascending=False).head(3))