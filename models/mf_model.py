import numpy as np
import pandas as pd


# =========================
# DATA PREP
# =========================

def prepare_mf_data(ratings_df):
    """
    Input:
        ratings_df: DataFrame with columns ['userId', 'movieId', 'rating']
    Output:
        user_map, item_map: dicts from raw IDs -> 0..n-1 indices
        inv_user_map, inv_item_map: reverse maps (indices -> raw IDs)
        user_ratings: list of length n_users, each = (item_indices, ratings)
        item_ratings: list of length n_items, each = (user_indices, ratings)
    """
    # Make sure columns exist
    cols_needed = {"userId", "movieId", "rating"}
    if not cols_needed.issubset(ratings_df.columns):
        raise ValueError(f"ratings_df must contain {cols_needed}")

    # Map raw IDs to 0..n-1
    unique_users = ratings_df["userId"].unique()
    unique_items = ratings_df["movieId"].unique()

    user_map = {u: idx for idx, u in enumerate(unique_users)}
    item_map = {i: idx for idx, i in enumerate(unique_items)}

    inv_user_map = {idx: u for u, idx in user_map.items()}
    inv_item_map = {idx: i for i, idx in item_map.items()}

    n_users = len(user_map)
    n_items = len(item_map)

    # Convert to index-based arrays
    u_idx = ratings_df["userId"].map(user_map).to_numpy()
    i_idx = ratings_df["movieId"].map(item_map).to_numpy()
    r_val = ratings_df["rating"].to_numpy(dtype=np.float32)

    # Build per-user and per-item lists
    user_ratings = [None] * n_users
    item_ratings = [None] * n_items

    # initialize as empty lists first
    tmp_user_items = [[] for _ in range(n_users)]
    tmp_user_vals  = [[] for _ in range(n_users)]
    tmp_item_users = [[] for _ in range(n_items)]
    tmp_item_vals  = [[] for _ in range(n_items)]

    for u, i, r in zip(u_idx, i_idx, r_val):
        tmp_user_items[u].append(i)
        tmp_user_vals[u].append(r)
        tmp_item_users[i].append(u)
        tmp_item_vals[i].append(r)

    # convert to numpy arrays
    for u in range(n_users):
        items = np.array(tmp_user_items[u], dtype=np.int32)
        vals  = np.array(tmp_user_vals[u], dtype=np.float32)
        user_ratings[u] = (items, vals)

    for i in range(n_items):
        users = np.array(tmp_item_users[i], dtype=np.int32)
        vals  = np.array(tmp_item_vals[i], dtype=np.float32)
        item_ratings[i] = (users, vals)

    return (
        user_map, item_map,
        inv_user_map, inv_item_map,
        user_ratings, item_ratings,
    )

# =========================
# ALS TRAINING
# =========================

def train_mf_als(user_ratings, item_ratings, n_factors=50, n_iters=10, reg=0.1, seed=42):
    """
    Train explicit-feedback MF via ALS.

    user_ratings: list of length n_users, each (item_indices, ratings)
    item_ratings: list of length n_items, each (user_indices, ratings)

    Returns:
        P: (n_users, n_factors) user latent matrix
        Q: (n_items, n_factors) item latent matrix
    """
    rng = np.random.default_rng(seed)
    n_users = len(user_ratings)
    n_items = len(item_ratings)

    # init latent factors
    P = 0.01 * rng.standard_normal(size=(n_users, n_factors))
    Q = 0.01 * rng.standard_normal(size=(n_items, n_factors))

    I_reg = reg * np.eye(n_factors, dtype=np.float32)

    for it in range(n_iters):
        # ----- update user factors -----
        for u in range(n_users):
            item_indices, ratings = user_ratings[u]
            if len(item_indices) == 0:
                continue

            Q_i = Q[item_indices]           # (k, f)
            r_u = ratings                   # (k,)

            # normal equations: (Q_i^T Q_i + λI) p_u = Q_i^T r_u
            A = Q_i.T @ Q_i + I_reg
            b = Q_i.T @ r_u
            P[u] = np.linalg.solve(A, b)

        # ----- update item factors -----
        for i in range(n_items):
            user_indices, ratings = item_ratings[i]
            if len(user_indices) == 0:
                continue

            P_u = P[user_indices]           # (k, f)
            r_i = ratings                   # (k,)

            A = P_u.T @ P_u + I_reg
            b = P_u.T @ r_i
            Q[i] = np.linalg.solve(A, b)

        # (Optional) you can print training iteration count
        print(f"[ALS] Finished iteration {it+1}/{n_iters}")

    return P, Q


# =========================
# INFER NEW USER EMBEDDING
# =========================

def infer_user_embedding(rated_movie_ids, ratings, item_map, Q, reg=0.1):
    """
    Infer a new user's latent vector p_new via least squares:

        minimize || r - Q_I p ||^2 + reg * ||p||^2

    Inputs:
        rated_movie_ids: list/array of raw movie IDs rated by this user
        ratings:         list/array of corresponding numeric ratings
        item_map:        dict raw movieId -> internal index
        Q:               (n_items, n_factors) item latent matrix
        reg:             L2 regularization

    Output:
        p_new: (n_factors,) numpy array
    """
    # map raw movieIds -> internal indices, filter unknowns
    item_indices = [item_map[m] for m in rated_movie_ids if m in item_map]

    if len(item_indices) == 0:
        raise ValueError("No rated movies found in item_map for this user.")

    item_indices = np.array(item_indices, dtype=np.int32)
    ratings = np.array(ratings, dtype=np.float32)

    Q_i = Q[item_indices]      # (k, f)
    r_u = ratings              # (k,)

    n_factors = Q.shape[1]
    I_reg = reg * np.eye(n_factors, dtype=np.float32)

    A = Q_i.T @ Q_i + I_reg    # (f, f)
    b = Q_i.T @ r_u            # (f,)

    p_new = np.linalg.solve(A, b)
    return p_new


# =========================
# PREDICTION + TOP-K
# =========================

def mf_predict_single(user_vec, movie_id, item_map, Q):
    """
    Predict rating for a single movie given inferred user_vec.

    user_vec: (n_factors,) latent vector (p_new or P[u])
    movie_id: raw movieId
    item_map: raw movieId -> internal index
    Q:        item latent matrix
    """
    if movie_id not in item_map:
        # Movie unseen during training; MF can't handle it (content model will).
        return None

    i_idx = item_map[movie_id]
    q_i = Q[i_idx]
    return float(user_vec @ q_i)


def mf_recommend_top_k(user_vec, Q, inv_item_map, k=10, exclude_movie_ids=None):
    """
    Recommend top-k movies for a user_vec from MF alone.

    user_vec: (n_factors,)
    Q:        (n_items, n_factors)
    inv_item_map: dict internal index -> raw movieId
    exclude_movie_ids: optional set of raw movieIds to exclude (already seen)

    Returns:
        list of (movieId, score) sorted by descending score
    """
    scores = Q @ user_vec  # (n_items,)

    # Convert to (movieId, score) pairs
    results = []
    for i_idx, s in enumerate(scores):
        movie_id = inv_item_map[i_idx]
        if exclude_movie_ids and movie_id in exclude_movie_ids:
            continue
        results.append((movie_id, float(s)))

    # sort by score desc and take top-k
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]

