
# models/content_model.py

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


# 1. Build movie feature matrix (genres + year)
def build_movie_features(movies_df):
    """
    Input:  movies_df with columns ['movieId', 'title', 'genres']
    Output: movie_features_df (movieId + feature cols), feature_cols list
    """
    df = movies_df.copy()

    # --- extract year from title "(YYYY)" ---
    df["year"] = (
        df["title"]
        .str.extract(r"\((\d{4})\)")
        .iloc[:, 0]
        .astype("float32")
    )
    df["year"] = df["year"].fillna(df["year"].median())

    # --- genres multi-hot ---
    # genres like "Action|Adventure|Sci-Fi"
    genre_dummies = df["genres"].str.get_dummies(sep="|").astype("float32")

    # combine
    feature_df = pd.concat([df[["movieId", "year"]], genre_dummies], axis=1)

    feature_cols = [c for c in feature_df.columns if c != "movieId"]
    return feature_df, feature_cols


# 2. Train global Ridge model (rating ~ movie features)
def train_global_ridge(train_df, movie_features_df, feature_cols, alpha=5.0):
    """
    train_df: ratings train split with ['userId','movieId','rating']
    movie_features_df: from build_movie_features
    feature_cols: list of feature column names
    alpha: Ridge regularization strength

    Returns: fitted Ridge model
    """
    merged = train_df.merge(movie_features_df, on="movieId", how="inner")
    X = merged[feature_cols].to_numpy(dtype=np.float32)
    y = merged["rating"].to_numpy(dtype=np.float32)

    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


# 3. Evaluate global Ridge (MAE)
def evaluate_global_ridge(test_df, movie_features_df, feature_cols, model):
    merged = test_df.merge(movie_features_df, on="movieId", how="inner")
    X = merged[feature_cols].to_numpy(dtype=np.float32)
    y_true = merged["rating"].to_numpy(dtype=np.float32)

    y_pred = model.predict(X)
    mae = float(np.mean(np.abs(y_pred - y_true)))
    return mae


# 4. Predict scores for a set of movies
def predict_content_scores(movie_ids, movie_features_df, feature_cols, model):
    """
    movie_ids: iterable of raw movieIds
    Returns: dict {movieId: predicted_rating}
    """
    sub = movie_features_df[movie_features_df["movieId"].isin(movie_ids)]
    if sub.empty:
        return {}

    X = sub[feature_cols].to_numpy(dtype=np.float32)
    preds = model.predict(X)

    return dict(zip(sub["movieId"].tolist(), preds.tolist()))

