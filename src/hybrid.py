"""Does blending item-item CF with recent popularity beat either one alone?

Two ideas are tested, both scored on the validation period only (the test period stays untouched):
  1. Similarity built from all history vs. from the last 2 years of likes only.
  2. A blend:  score = (1 - w) * personal_score + w * recent_popularity,  for w from 0 to 1.
     w = 0 is pure item-item CF, w = 1 is pure "popular recently".
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from baselines import K, LIKED, N_USERS, RECENT_START, SEED, evaluate, top_unseen

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

N_ITEMS = 10_000       # use only the most-rated movies (lower this if your Mac struggles)
CHUNK = 1_000
BATCH = 1_000
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
SIM_START = int(pd.Timestamp("2020-07-01").timestamp())   # "recent behaviour" = last 2 years of train


def likes_matrix(likes, user_pos, item_pos, n_users, n_items):
    return sparse.csr_matrix(
        (np.ones(len(likes), dtype=np.float32),
         (likes["userId"].map(user_pos).to_numpy(), likes["movieId"].map(item_pos).to_numpy())),
        shape=(n_users, n_items),
    )


def similarity_from(X, n_items):
    """Cosine similarity between movies (columns of X), computed one block at a time."""
    norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    Xn = (X @ sparse.diags((1.0 / norms).astype(np.float32))).tocsc()
    XnT = Xn.T.tocsr()
    S = np.zeros((n_items, n_items), dtype=np.float32)
    for a in range(0, n_items, CHUNK):
        S[:, a:a + CHUNK] = (XnT @ Xn[:, a:a + CHUNK]).toarray()
    np.fill_diagonal(S, 0.0)
    return S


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

    counts = train.groupby("movieId").size()
    items = counts.nlargest(N_ITEMS).index.to_numpy()
    n_items = len(items)
    item_pos = pd.Series(np.arange(n_items), index=items)
    all_users = train["userId"].unique()
    user_pos = pd.Series(np.arange(len(all_users)), index=all_users)
    cand = train[train["movieId"].isin(items)]
    liked = cand[cand["rating"] >= LIKED]

    def matrix(df):
        return likes_matrix(df, user_pos, item_pos, len(all_users), n_items)

    X_all = matrix(liked)
    X_eval = X_all[user_pos[users].to_numpy()]
    ev = cand[cand["userId"].isin(users)]
    row_of = pd.Series(np.arange(len(users)), index=users)
    Seen = sparse.csr_matrix(
        (np.ones(len(ev), dtype=np.float32),
         (ev["userId"].map(row_of).to_numpy(), ev["movieId"].map(item_pos).to_numpy())),
        shape=(len(users), n_items),
    )

    # Recent popularity (last 6 months of train), scaled to 0-1
    recent_counts = train[train["timestamp"] >= RECENT_START].groupby("movieId").size()
    recent_ranked = recent_counts.sort_values(ascending=False).index.to_numpy()
    pop = np.log1p(recent_counts.reindex(items).fillna(0).to_numpy()).astype(np.float32)
    pop /= max(pop.max(), 1e-9)

    results = {"Popular recently (baseline, all movies)": evaluate(
        {u: top_unseen(recent_ranked, seen_all[u]) for u in users}, relevant, len(catalog))}

    variants = [("Similarity from all history", liked),
                ("Similarity from last 2 years", liked[liked["timestamp"] >= SIM_START])]
    for name, likes in variants:
        S = similarity_from(matrix(likes), n_items)
        print(f"{name}: similarity ready ({time.time() - t0:.0f}s)")
        recs = {w: {} for w in WEIGHTS}
        for start in range(0, len(users), BATCH):
            sl = slice(start, start + BATCH)
            cf = np.asarray(X_eval[sl] @ S)
            cf /= np.maximum(cf.max(axis=1, keepdims=True), 1e-9)   # each user's best CF score = 1
            seen_mask = Seen[sl].toarray() > 0
            for w in WEIGHTS:
                scores = (1 - w) * cf + w * pop
                scores[seen_mask] = -np.inf
                top = np.argpartition(-scores, K, axis=1)[:, :K]
                top_scores = np.take_along_axis(scores, top, axis=1)
                order = np.argsort(-top_scores, axis=1)
                top = np.take_along_axis(top, order, axis=1)
                top_scores = np.take_along_axis(top_scores, order, axis=1)
                for j, u in enumerate(users[sl]):
                    recs[w][u] = [items[i] for i, s in zip(top[j], top_scores[j]) if np.isfinite(s)]
        for w in WEIGHTS:
            results[f"{name}, popularity weight {w:.2f}"] = evaluate(recs[w], relevant, len(catalog))
        del S

    table = pd.DataFrame(results).T
    table["Coverage"] = (table["Coverage"] * 100).round(2).astype(str) + "%"
    for col in ["HitRate@10", "Recall@10", "NDCG@10"]:
        table[col] = table[col].round(4)
    print()
    print(table.to_string())
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()