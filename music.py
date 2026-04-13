import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# TITLE
# =========================
st.set_page_config(page_title="Music Recommender", layout="centered")
st.title("🎵 Music Playlist Recommendation System")

# =========================
# LOAD DATA
# =========================
df = pd.DataFrame({
    "user_id": [1,1,1,2,2,3,3,4,4,5],
    "song": ["SongA","SongB","SongC","SongA","SongC",
             "SongB","SongD","SongA","SongD","SongC"],
    "artist": ["A","B","C","A","C","B","D","A","D","C"],
    "genre": ["Pop","Rock","Pop","Pop","Pop","Rock","Jazz","Pop","Jazz","Pop"],
    "play_count": [10,8,6,9,7,5,9,6,8,10]
})

# =========================
# ENCODE DATA
# =========================
df["user_id"] = df["user_id"].astype("category").cat.codes
df["song"] = df["song"].astype("category")

song_mapping = dict(enumerate(df["song"].cat.categories))
df["song"] = df["song"].cat.codes

# =========================
# USER-ITEM MATRIX
# =========================
user_song = df.pivot_table(index="user_id", columns="song", values="play_count").fillna(0)

# =========================
# SIMILARITY
# =========================
user_sim = cosine_similarity(user_song)

# =========================
# PREDICTION
# =========================
pred = np.dot(user_sim, user_song)
pred_df = pd.DataFrame(pred, index=user_song.index, columns=user_song.columns)

# =========================
# RECOMMEND FUNCTION
# =========================
def recommend(user_id, n=3):
    scores = pred_df.loc[user_id]
    top_songs = scores.sort_values(ascending=False).head(n)
    
    # Convert song IDs back to names
    result = [song_mapping[i] for i in top_songs.index]
    return result

# =========================
# UI
# =========================
st.sidebar.header("User Selection")
user = st.sidebar.selectbox("Choose User ID", user_song.index)

if st.button("🎶 Get Playlist"):
    recommendations = recommend(user)
    
    st.subheader("Recommended Songs 🎧")
    
    for i, song in enumerate(recommendations, 1):
        st.write(f"{i}. {song}")

    # Chart
    scores = pred_df.loc[user].sort_values(ascending=False).head(3)
    st.bar_chart(scores)