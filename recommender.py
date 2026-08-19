"""
Movie Recommender System
--------------------------
Implements two recommendation approaches:
1. Content-based filtering (genre similarity via TF-IDF + cosine similarity)
2. Collaborative filtering (user-based, via a user-item ratings matrix)
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")


# ---------------------------------------------------------------
# 1. Content-based recommender (genre similarity)
# ---------------------------------------------------------------
def build_content_recommender(movies_df):
    tfidf = TfidfVectorizer(token_pattern=r"[^|]+")
    genre_matrix = tfidf.fit_transform(movies_df["genres"])
    sim_matrix = cosine_similarity(genre_matrix)
    return sim_matrix


def recommend_by_content(title, movies_df, sim_matrix, top_n=5):
    idx = movies_df.index[movies_df["title"] == title][0]
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]
    return movies_df.iloc[[i for i, _ in scores]][["title", "genres", "year"]]


# ---------------------------------------------------------------
# 2. Collaborative filtering (user-based)
# ---------------------------------------------------------------
def build_user_item_matrix(ratings_df):
    return ratings_df.pivot_table(index="user_id", columns="movie_id", values="rating")


def recommend_by_collaborative(user_id, user_item_matrix, movies_df, top_n=5):
    matrix_filled = user_item_matrix.fillna(0)
    sim = cosine_similarity(matrix_filled)
    user_idx = list(user_item_matrix.index).index(user_id)
    similar_users = np.argsort(sim[user_idx])[::-1][1:11]  # top 10 similar users

    similar_user_ratings = matrix_filled.iloc[similar_users]
    scores = similar_user_ratings.mean(axis=0)

    already_rated = user_item_matrix.loc[user_id].dropna().index
    scores = scores.drop(labels=[m for m in already_rated if m in scores.index])
    top_movie_ids = scores.sort_values(ascending=False).head(top_n).index

    return movies_df[movies_df["movie_id"].isin(top_movie_ids)][["title", "genres", "year"]]


if __name__ == "__main__":
    print("=== Content-Based Recommendations ===")
    sim_matrix = build_content_recommender(movies)
    sample_title = movies["title"].iloc[0]
    print(f"Because you watched '{sample_title}':")
    print(recommend_by_content(sample_title, movies, sim_matrix).to_string(index=False))

    print("\n=== Collaborative Filtering Recommendations ===")
    user_item_matrix = build_user_item_matrix(ratings)
    sample_user = user_item_matrix.index[0]
    print(f"Recommended for User {sample_user}:")
    print(recommend_by_collaborative(sample_user, user_item_matrix, movies).to_string(index=False))
