"""Item-to-item collaborative filtering: "people who liked this also liked ...".

Two movies are similar if many of the same users liked both (cosine similarity on the
"liked" matrix, where liked = rating of 4.0 or more). A user's recommendations are the
unseen movies most similar to the movies they already liked. Users with nothing usable
fall back to recently popular movies.

Only the most-rated movies are used, so the similarity table (movies x movies) fits in memory.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from baselines import K, LIKED, N_USERS, RECENT_START, SEED, evaluate, top_unseen

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

N_ITEMS = 10_000         # use only the most-rated movies (lower this if your Mac struggles)
CHUNK = 1_000            # similarities are computed this many movies at a time
BATCH = 1_000            # users scored per batch
MIN_RECENT_RATINGS = 20  # "recently active" = at least this many train ratings since RECENT_START


def main():
    t0 = time.time()
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    catalog = train["movieId"].unique()
    rng = np.random.default_rng(SEED)

    # Same evaluation users as baselines.py
    liked_val = val[(val["rating"] >= LIKED) & val["userId"].isin(train["userId"].unique())]
    eligible = liked_val["userId"].unique()
    users = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)
    relevant = {u: set(g) for u, g in liked_val[liked_val["userId"].isin(users)].groupby("userId")["movieId"]}
    seen_all = {u: set(g) for u, g in train[train["userId"].isin(users)].groupby("userId")["movieId"]}
    print(f"Evaluating on {len(users):,} users")

    # Candidate movies: the most-rated ones in train
    counts = train.groupby("movieId").size()
    items = counts.nlargest(N_ITEMS).index.to_numpy()
    n_items = len(items)
    item_pos = pd.Series(np.arange(n_items), index=items)
    all_users = train["userId"].unique()
    user_pos = pd.Series(np.arange(len(all_users)), index=all_users)
    cand = train[train["movieId"].isin(items)]

    # users x movies matrix: 1 where the user liked the movie
    liked = cand[cand["rating"] >= LIKED]
    X = sparse.csr_matrix(
        (np.ones(len(liked), dtype=np.float32),
         (liked["userId"].map(user_pos).to_numpy(), liked["movieId"].map(item_pos).to_numpy())),
        shape=(len(all_users), n_items),
    )
    norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    Xn = (X @ sparse.diags((1.0 / norms).astype(np.float32))).tocsc()
    print(f"Matrix built: {len(all_users):,} users x {n_items:,} movies, {X.nnz:,} likes ({time.time() - t0:.0f}s)")

    # Movie-to-movie cosine similarity, one block of columns at a time
    S = np.zeros((n_items, n_items), dtype=np.float32)
    XnT = Xn.T.tocsr()
    for a in range(0, n_items, CHUNK):
        S[:, a:a + CHUNK] = (XnT @ Xn[:, a:a + CHUNK]).toarray()
        print(f"  similarity: {min(a + CHUNK, n_items):,}/{n_items:,} movies ({time.time() - t0:.0f}s)")
    np.fill_diagonal(S, 0.0)

    # Evaluation users: what they liked, and what they have already rated
    X_eval = X[user_pos[users].to_numpy()]
    n_liked = np.diff(X_eval.indptr)
    ev = cand[cand["userId"].isin(users)]
    row_of = pd.Series(np.arange(len(users)), index=users)
    Seen = sparse.csr_matrix(
        (np.ones(len(ev), dtype=np.float32),
         (ev["userId"].map(row_of).to_numpy(), ev["movieId"].map(item_pos).to_numpy())),
        shape=(len(users), n_items),
    )

    recent_counts = train[train["timestamp"] >= RECENT_START].groupby("movieId").size()
    recent_ranked = recent_counts.sort_values(ascending=False).index.to_numpy()
    active = recent_counts.reindex(items).fillna(0).to_numpy() >= MIN_RECENT_RATINGS

    def recommend(allowed):
        recs, fallbacks = {}, 0
        for start in range(0, len(users), BATCH):
            sl = slice(start, start + BATCH)
            scores = np.asarray(X_eval[sl] @ S)
            scores[Seen[sl].toarray() > 0] = -np.inf
            if allowed is not None:
                scores[:, ~allowed] = -np.inf
            top = np.argpartition(-scores, K, axis=1)[:, :K]
            top_scores = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-top_scores, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            top_scores = np.take_along_axis(top_scores, order, axis=1)
            for j, u in enumerate(users[sl]):
                picks = [items[i] for i, s in zip(top[j], top_scores[j]) if np.isfinite(s)]
                if n_liked[start + j] == 0 or not picks:
                    picks = top_unseen(recent_ranked, seen_all[u])
                    fallbacks += 1
                recs[u] = picks
        return recs, fallbacks

    results = {}
    results["Popular recently (baseline)"] = evaluate(
        {u: top_unseen(recent_ranked, seen_all[u]) for u in users}, relevant, len(catalog))
    recs, fb = recommend(None)
    results["Item-item CF"] = evaluate(recs, relevant, len(catalog))
    recs, fb_active = recommend(active)
    results["Item-item CF, recently active movies only"] = evaluate(recs, relevant, len(catalog))

    table = pd.DataFrame(results).T
    table["Coverage"] = (table["Coverage"] * 100).round(2).astype(str) + "%"
    for col in ["HitRate@10", "Recall@10", "NDCG@10"]:
        table[col] = table[col].round(4)
    print()
    print(table.to_string())
    print(f"\nUsers who fell back to recent popularity: {fb} (all movies), {fb_active} (active movies only)")
    print(f"Total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()