"""Generates a synthetic movies + user ratings dataset."""
import numpy as np
import pandas as pd

np.random.seed(11)

genres_pool = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Thriller", "Animation", "Horror"]

titles = [
    "Silent Horizon", "Last Signal", "Crimson Tide City", "Neon Waltz", "The Long Way Home",
    "Echoes of Tomorrow", "Paper Moonlight", "Iron Harvest", "Whispering Pines", "Glass Kingdom",
    "The Forgotten Map", "Midnight Runner", "Velvet Skies", "Broken Compass", "Starlit Avenue",
    "The Quiet War", "Golden Hour", "Shattered Reflections", "Wildfire Season", "Coastal Drift",
    "The Ember Trail", "Frozen Static", "Lanternfish", "Second Sunrise", "The Paper Crane",
    "Nightshade City", "Fault Lines", "The Amber Room", "Static Bloom", "Hollow Point",
    "Rustbelt Dreams", "The Cartographer", "Salt & Circuit", "Umbra", "Driftwood Radio",
    "The Last Cartouche", "Ashen Fields", "Sable Harbor", "Wintergreen", "The Hourglass Garden",
]

n_movies = len(titles)
movies = pd.DataFrame({
    "movie_id": range(1, n_movies + 1),
    "title": titles,
    "genres": [
        "|".join(np.random.choice(genres_pool, size=np.random.randint(1, 3), replace=False))
        for _ in range(n_movies)
    ],
    "year": np.random.randint(1998, 2024, n_movies),
})
movies.to_csv("data/movies.csv", index=False)

n_users = 150
n_ratings = 2500
user_ids = np.random.randint(1, n_users + 1, n_ratings)
movie_ids = np.random.randint(1, n_movies + 1, n_ratings)
ratings_vals = np.clip(np.round(np.random.normal(3.4, 1.0, n_ratings) * 2) / 2, 0.5, 5.0)

ratings = pd.DataFrame({
    "user_id": user_ids,
    "movie_id": movie_ids,
    "rating": ratings_vals,
}).drop_duplicates(subset=["user_id", "movie_id"])

ratings.to_csv("data/ratings.csv", index=False)
print(f"Generated {len(movies)} movies and {len(ratings)} ratings")
