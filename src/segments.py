"""Who does each clerk win for?

Compares Clerk A (popular lately) with Clerk B (similar to what the person liked, learned from
the last 2 years of behaviour) on the validation period, for different kinds of people:
  - how many movies they had rated before July 2022
  - how mainstream their taste is (how popular the movies they liked were)
It also shows how often the two clerks hit for the same people.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from baselines import K, LIKED, N_USERS, RECENT_START, SEED, top_unseen
from hybrid import BATCH, N_ITEMS, SIM_START, likes_matrix, similarity_from

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"


def per_user_scores(recs, relevant, users):
    """For each user: did any suggestion hit (1/0), and the NDCG@10 of their list."""
    discounts = 1.0 / np.log2(np.arange(2, K + 2))
    hit, ndcg = [], []
    for u in users:
        rel = relevant[u]
        flags = np.array([m in rel for m in recs[u]], dtype=float)
        hit.append(float(flags.sum() > 0))
        ideal = discounts[: min(K, len(rel))].sum()
        ndcg.append((flags * discounts[: len(flags)]).sum() / ideal)
    return pd.DataFrame({"hit": hit, "ndcg": ndcg}, index=users)


def compare(df, group_col, title):
    rows = []
    for name, g in df.groupby(group_col, observed=True):
        d = g["hit_b"] - g["hit_a"]
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        diff = d.mean()
        if diff > 2 * se and diff > 0:
            verdict = "Clerk B"
        elif diff < -2 * se and diff < 0:
            verdict = "Clerk A"
        else:
            verdict = "no clear winner"
        rows.append({
            title: name, "People": len(g),
            "Clerk A hit%": round(100 * g["hit_a"].mean(), 1),
            "Clerk B hit%": round(100 * g["hit_b"].mean(), 1),
            "B minus A": round(100 * diff, 1),
            "Clear winner?": verdict,
        })
    print()
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    t0 = time.time()
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    rng = np.random.default_rng(SEED)

    # Same evaluation users as the earlier scripts
    liked_val = val[(val["rating"] >= LIKED) & val["userId"].isin(train["userId"].unique())]
    eligible = liked_val["userId"].unique()
    users = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)
    relevant = {u: set(g) for u, g in liked_val[liked_val["userId"].isin(users)].groupby("userId")["movieId"]}
    seen_all = {u: set(g) for u, g in train[train["userId"].isin(users)].groupby("userId")["movieId"]}
    print(f"Evaluating on {len(users):,} users")

    # Clerk A: popular lately
    recent_counts = train[train["timestamp"] >= RECENT_START].groupby("movieId").size()
    recent_ranked = recent_counts.sort_values(ascending=False).index.to_numpy()
    recs_a = {u: top_unseen(recent_ranked, seen_all[u]) for u in users}

    # Clerk B: item-to-item similarity learned from the last 2 years of likes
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

    X_eval = matrix(liked)[user_pos[users].to_numpy()]
    ev = cand[cand["userId"].isin(users)]
    row_of = pd.Series(np.arange(len(users)), index=users)
    Seen = sparse.csr_matrix(
        (np.ones(len(ev), dtype=np.float32),
         (ev["userId"].map(row_of).to_numpy(), ev["movieId"].map(item_pos).to_numpy())),
        shape=(len(users), n_items),
    )
    S = similarity_from(matrix(liked[liked["timestamp"] >= SIM_START]), n_items)
    print(f"Similarity ready ({time.time() - t0:.0f}s)")

    recs_b = {}
    for start in range(0, len(users), BATCH):
        sl = slice(start, start + BATCH)
        scores = np.asarray(X_eval[sl] @ S)
        scores[Seen[sl].toarray() > 0] = -np.inf
        top = np.argpartition(-scores, K, axis=1)[:, :K]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        top_scores = np.take_along_axis(top_scores, order, axis=1)
        for j, u in enumerate(users[sl]):
            picks = [items[i] for i, s in zip(top[j], top_scores[j]) if np.isfinite(s)]
            recs_b[u] = picks or top_unseen(recent_ranked, seen_all[u])

    a = per_user_scores(recs_a, relevant, users)
    b = per_user_scores(recs_b, relevant, users)
    df = pd.DataFrame({"hit_a": a["hit"], "hit_b": b["hit"], "ndcg_a": a["ndcg"], "ndcg_b": b["ndcg"]})

    # Describe each person: how much history, and how mainstream their taste is
    df["n_ratings"] = train.groupby("userId").size().reindex(users).to_numpy()
    popularity_pct = counts.rank(pct=True)      # 1.0 = most-rated movie, near 0 = rarely rated
    mine = train[train["userId"].isin(users) & (train["rating"] >= LIKED)]
    taste = mine["movieId"].map(popularity_pct).groupby(mine["userId"]).mean().reindex(users)
    df["taste"] = taste.fillna(taste.median()).to_numpy()
    df["History"] = pd.cut(df["n_ratings"], [0, 49, 99, 249, np.inf],
                           labels=["20-49 ratings", "50-99 ratings", "100-249 ratings", "250+ ratings"])
    df["Taste"] = pd.qcut(df["taste"].rank(method="first"), 3,
                          labels=["niche taste", "in between", "mainstream taste"])
    df["Everyone"] = "all people"

    print("\nOVERALL")
    compare(df, "Everyone", "Group")
    print("\nBY HOW MUCH THEY HAD RATED BEFORE JULY 2022")
    compare(df, "History", "Group")
    print("\nBY HOW MAINSTREAM THEIR TASTE IS (based on the movies they liked)")
    compare(df, "Taste", "Group")

    both = ((df["hit_a"] == 1) & (df["hit_b"] == 1)).mean() * 100
    only_a = ((df["hit_a"] == 1) & (df["hit_b"] == 0)).mean() * 100
    only_b = ((df["hit_a"] == 0) & (df["hit_b"] == 1)).mean() * 100
    neither = ((df["hit_a"] == 0) & (df["hit_b"] == 0)).mean() * 100
    print("\nOUT OF EVERY 100 PEOPLE:")
    print(f"  {both:5.1f} get a hit from both clerks")
    print(f"  {only_a:5.1f} get a hit from Clerk A only (popular lately)")
    print(f"  {only_b:5.1f} get a hit from Clerk B only (similar to what they liked)")
    print(f"  {neither:5.1f} get a hit from neither")
    print(f"If we could always pick the better clerk for each person, the hit rate would be "
          f"{both + only_a + only_b:.1f}%  (Clerk A alone: {100 * df['hit_a'].mean():.1f}%).")
    print(f"Total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()