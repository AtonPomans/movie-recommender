#!/usr/bin/env python3
import sys
import os
BASE = "/home/arpper/jupyter/cs4771/movie_recommender" # project root
os.chdir(BASE) # working dir for this script
sys.path.append(BASE) # update dir for python

import json
import re
import numpy as np
import pandas as pd
import pickle

# -------------------------------
# Imports from your project
# -------------------------------
from models.mf_model import infer_user_embedding
from models.content_model import predict_content_scores
from models.hybrid_model import hybrid_top_k

# -------------------------------
# Paths
# -------------------------------
BASE = "/home/arpper/jupyter/cs4771/movie_recommender"

# -------------------------------
# Helpers
# -------------------------------
def extract_year(title):
    """Extract year from MovieLens title string."""
    m = re.search(r"\((\d{4})\)", title)
    return int(m.group(1)) if m else None

# -------------------------------
# Load models + data (once)
# -------------------------------
Q = np.load(f"{BASE}/models/Q.npy")

item_map = {int(k): v for k, v in json.load(open(f"{BASE}/models/item_map.json")).items()}
inv_item_map = {v: k for k, v in item_map.items()}

content_model = pickle.load(open(f"{BASE}/models/content_ridge.pkl", "rb"))
movie_features_df = pd.read_csv(f"{BASE}/models/movie_features.csv")
feature_cols = json.load(open(f"{BASE}/models/content_feature_cols.json"))

with open(f"{BASE}/models/hybrid_weight.txt") as f:
    best_w = float(f.read())

# MovieLens metadata (SOURCE OF TRUTH)
movies_df = pd.read_csv(f"{BASE}/data/ml-32m/movies.csv")

# -------------------------------
# Read request from stdin
# -------------------------------
payload = json.load(sys.stdin)

ratings_payload = payload.get("ratings", [])
filters = payload.get("Filters", {})

genres = filters.get("genres", [])
min_year = filters.get("minYear", 0)
max_year = filters.get("maxYear", 9999)

# -------------------------------
# Build user input
# -------------------------------
rated_movie_ids = [r["movieId"] for r in ratings_payload]
ratings = [r["rating"] for r in ratings_payload]

valid_ids = [mid for mid in rated_movie_ids if mid in item_map]
valid_ratings = [r for mid, r in zip(rated_movie_ids, ratings) if mid in item_map]

if not valid_ids:
    print(json.dumps({"error": "No valid movie IDs"}))
    sys.exit(0)

# -------------------------------
# Infer user embedding
# -------------------------------
p_user = infer_user_embedding(
    valid_ids,
    valid_ratings,
    item_map,
    Q
)

# -------------------------------
# Content predictions (all movies)
# -------------------------------
content_scores = predict_content_scores(
    movie_ids=list(item_map.keys()),
    movie_features_df=movie_features_df,
    feature_cols=feature_cols,
    model=content_model
)

# -------------------------------
# Hybrid recommendations (unfiltered)
# -------------------------------
recs = hybrid_top_k(
    p_user,
    Q,
    content_scores,
    inv_item_map,
    w=best_w,
    k=300,  # large pool before filtering
    exclude_movie_ids=set(valid_ids)
)

# -------------------------------
# Apply filters USING MovieLens metadata
# -------------------------------
filtered_recs = []

for mid, score in recs:
    row = movies_df[movies_df.movieId == mid]
    if row.empty:
        continue

    title = row.iloc[0]["title"]
    genres_str = row.iloc[0]["genres"]
    movie_genres = genres_str.split("|")

    year = extract_year(title)
    if year is None:
        continue

    # Year filter
    if not (min_year <= year <= max_year):
        continue

    # Genre filter
    if genres:
        if not any(g in movie_genres for g in genres):
            continue

    filtered_recs.append((mid, float(score)))

# -------------------------------
# Return JSON
# -------------------------------
filtered_recs = filtered_recs[:25]
print(json.dumps({"recommendations": filtered_recs}))






# #!/usr/bin/env python3
# import sys
# import os
# BASE = "/home/arpper/jupyter/cs4771/movie_recommender" # project root
# os.chdir(BASE) # working dir for this script
# sys.path.append(BASE) # update dir for python
#
# import json
# import numpy as np
# import pandas as pd
# import pickle
#
# from models.mf_model import infer_user_embedding
# from models.content_model import predict_content_scores
# from models.hybrid_model import hybrid_top_k
#
# def extract_year(title):
#     import re
#     m = re.search(r"\((\d{4})\)", title)
#     return int(m.group(1)) if m else None
#
# ## load models once at start
# Q = np.load("models/Q.npy")
# item_map = {int(k): v for k, v in json.load(open("models/item_map.json")).items()}
# inv_item_map = {v: k for k, v in item_map.items()}
#
# movies_df = pd.read_csv(f"{BASE}/data/ml-32m/movies.csv")
#
# content_model = pickle.load(open("models/content_ridge.pkl", "rb"))
# movie_features_df = pd.read_csv("models/movie_features.csv")
# feature_cols = json.load(open("models/content_feature_cols.json"))
#
# with open("models/hybrid_weight.txt") as f:
#     best_w = float(f.read())
#
# # precompute content predictions
# content_scores = predict_content_scores(
#     movie_ids=list(item_map.keys()),
#     movie_features_df=movie_features_df,
#     feature_cols=feature_cols,
#     model=content_model
# )
#
#
# ## read JSON from STDIN
# payload = json.load(sys.stdin)
#
# rated_movie_ids = [item["movieId"] for item in payload["ratings"]]
# ratings = [item["rating"] for item in payload["ratings"]]
#
# # filter movies missing from MF training
# valid_ids = [m for m in rated_movie_ids if m in item_map]
# valid_ratings = [r for m, r in zip(rated_movie_ids, ratings) if m in item_map]
#
# if not valid_ids:
#     print(json.dumps({"error": "No valid movie IDs"}))
#     sys.exit(1)
#
#
# ## infer user embedding
# p_new = infer_user_embedding(valid_ids, valid_ratings, item_map, Q)
#
#
# ## compute hybrid recommendations
# recs = hybrid_top_k(
#     p_new,
#     Q,
#     content_scores,
#     inv_item_map,
#     w=best_w,
#     k=2000, # large pool to allow for filtering
#     exclude_movie_ids=set(valid_ids)
# )
#
#
# ## apply filtering
# filters = payload.get("filters", {})
# genres = filters.get("genres", [])
# min_year = filters.get("minYear", 0)
# max_year = filters.get("maxYear", 9999)
# filters_active = bool(genres) or min_year != 0 or max_year != 9999
#
# # with open(f"{BASE}/data/movie_metadata.json") as f:
# #     metadata = json.load(f)
#
# def movie_passes_filters(mid):
#     # if filters are empty/default, continue movie through
#     if not filters_active:
#         return True
#     # skip movies missing metadata
#     if mid not in metadata:
#         return False
#
#     meta = metadata[mid]
#
#     # Year filter
#     if not (min_year <= meta["year"] <= max_year):
#         return False
#
#     # Genre filter
#     if genres:
#         if not any(g in meta["genres"] for g in genres):
#             return False
#
#     return True
#
# filtered_recs = [(mid, score) for mid, score in recs if movie_passes_filters(mid)]
#
#
# ## print JSON output
# filtered_recs = filtered_recs[:25]
# print(json.dumps({"recommendations": filtered_recs}))
#
