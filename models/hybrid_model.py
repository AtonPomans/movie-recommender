
# models/hybrid_model.py

import numpy as np

# 1. hybrid prediction for a single movie (MF + Content)
def hybrid_score(p_user, q_item, content_pred, w):
    """
    Hybrid score:
        P_hybrid = w * MF + (1 - w) * Content

    p_user: user latent vector (existing or inferred)
    q_item: item latent vector (from Q)
    content_pred: float (Ridge prediction for this movie)
    w: weight in [0, 1]
    """
    mf_score = float(np.dot(p_user, q_item))
    return w * mf_score + (1 - w) * content_pred


# 2. recommend top-K movies with hybrid scoring
def hybrid_top_k(
    p_user,
    Q,
    content_scores_dict,
    inv_item_map,
    w=0.7,
    k=10,
    exclude_movie_ids=None,
    allowed_movie_ids=None
):
    """
    Compute hybrid recommendation list:
        score = w * (p_user @ q_i) + (1-w) * content_score[i]

    Q: item embedding matrix
    content_scores_dict: {movieId: content_pred}
    inv_item_map: index -> movieId
    """
    if exclude_movie_ids is None:
        exclude_movie_ids = set()

    results = []

    for i_idx in range(Q.shape[0]):
        movie_id = inv_item_map[i_idx]

        if movie_id in exclude_movie_ids:
            continue

        if allowed_movie_ids is not None and movie_id not in allowed_movie_ids:
            continue

        q_item = Q[i_idx]

        content_pred = content_scores_dict.get(movie_id, None)
        if content_pred is None:
            # If content missing, fallback to MF only
            content_pred = 0.0

        score = hybrid_score(p_user, q_item, content_pred, w)
        results.append((movie_id, float(score)))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]


# 3. Evaluate MAE for hybrid model (rating prediction)
def hybrid_mae(
    test_df,
    user_map,
    item_map,
    P,
    Q,
    movie_features_df,
    feature_cols,
    content_model,
    w
):
    """
    Computes hybrid MAE on explicit rating test set.
    """
    errors = []

    # Join for content predictions
    merged = test_df.merge(movie_features_df, on="movieId", how="inner")

    # Build feature matrix for content
    X = merged[feature_cols].to_numpy()

    # Precompute content preds
    content_preds = content_model.predict(X)

    for idx, (_, row) in enumerate(merged.iterrows()):
        user = row["userId"]
        movie = row["movieId"]
        true_r = row["rating"]

        if user not in user_map or movie not in item_map:
            continue

        u_idx = user_map[user]
        i_idx = item_map[movie]

        p_user = P[u_idx]
        q_item = Q[i_idx]
        content_pred = content_preds[idx]

        pred = hybrid_score(p_user, q_item, content_pred, w)
        errors.append(abs(pred - true_r))

    return np.mean(errors)

