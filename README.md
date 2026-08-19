# 🎬 Movie Recommender System

A hybrid recommendation engine built from scratch in Python, implementing both **content-based filtering** (genre similarity) and **collaborative filtering** (user behavior similarity) — the two foundational approaches behind real-world systems like Netflix and Spotify.

## 🧠 How It Works

### 1. Content-Based Filtering
Uses **TF-IDF vectorization** on movie genres, then **cosine similarity** to find movies with the most similar genre profiles to one a user liked.

```
Because you watched 'Silent Horizon':
→ The Amber Room, Umbra, Paper Moonlight, Sable Harbor, Whispering Pines
```

### 2. Collaborative Filtering
Builds a **user-item ratings matrix**, finds the most similar users via cosine similarity on rating patterns, and recommends what those similar users rated highly.

```
Recommended for User 1:
→ Broken Compass, Static Bloom, Wintergreen, The Hourglass Garden
```

## 🛠️ Tech Stack

- **Python** — pandas, numpy
- **ML** — scikit-learn (TF-IDF, cosine similarity)

## 📁 Project Structure

```
movie-recommender-system/
├── data/
│   ├── movies.csv          # Movie catalog with genres
│   └── ratings.csv         # User ratings
├── generate_data.py        # Synthetic data generator
├── recommender.py          # Both recommender implementations
├── requirements.txt
└── README.md
```

## ▶️ How to Run

```bash
pip install -r requirements.txt
python generate_data.py    # generates data/movies.csv and data/ratings.csv
python recommender.py      # runs both recommenders on sample inputs
```

## 🔍 Why Two Approaches?

| | Content-Based | Collaborative |
|---|---|---|
| **Uses** | Item attributes (genres) | Other users' behavior |
| **Cold-start friendly?** | ✅ Works for new users | ❌ Needs rating history |
| **Discovers new tastes?** | ❌ Stays close to known genres | ✅ Surfaces unexpected picks |

Combining both is how production systems get the best of both — this project demonstrates that hybrid intuition on a small scale.

## 💡 Next Steps

- Blend both scores into a single hybrid ranking
- Swap in matrix factorization (SVD) for collaborative filtering at scale
- Wrap in a simple Streamlit app for interactive recommendations
