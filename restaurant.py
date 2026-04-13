import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Restaurant Recommender")
st.title("🍽️ Restaurant Recommendation System")

# Dataset
df = pd.DataFrame({
    "user_id": [1,1,1,2,2,3,3,4,4,5],
    "restaurant": ["KFC","Dominos","BurgerKing","KFC","Subway",
                   "Dominos","PizzaHut","KFC","PizzaHut","Subway"],
    "cuisine": ["FastFood","Italian","FastFood","FastFood","Healthy",
                "Italian","Italian","FastFood","Italian","Healthy"],
    "rating": [5,4,3,4,5,2,5,3,4,5]
})

# Encode
df["user_id"] = df["user_id"].astype("category").cat.codes
df["restaurant"] = df["restaurant"].astype("category")
restaurant_map = dict(enumerate(df["restaurant"].cat.categories))
df["restaurant"] = df["restaurant"].cat.codes

# Matrix
user_item = df.pivot_table(index="user_id", columns="restaurant", values="rating").fillna(0)

# Similarity
user_sim = cosine_similarity(user_item)

# Prediction
pred = np.dot(user_sim, user_item)
pred_df = pd.DataFrame(pred, index=user_item.index, columns=user_item.columns)

# Recommend
def recommend(user_id, n=3):
    scores = pred_df.loc[user_id]
    top = scores.sort_values(ascending=False).head(n)
    return [restaurant_map[i] for i in top.index]

# UI
user = st.selectbox("Select User", user_item.index)

if st.button("🍴 Get Recommendations"):
    recs = recommend(user)

    st.subheader("Top Restaurants")
    for r in recs:
        st.write("👉", r)

    st.bar_chart(pred_df.loc[user].sort_values(ascending=False).head(3))