"""Simple recommenders that every later model must beat.

For a sample of validation users, each baseline recommends 10 movies the user has not
already rated. We check whether those include movies the user went on to like.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

K = 10
LIKED = 4.0
N_USERS = 20_000
SEED = 42
RECENT_START = int(pd.Timestamp("2022-01-01").timestamp())   # "recently popular" = last 6 months of train
MIN_RATINGS_FOR_BEST = 50


def top_unseen(ranked_items, seen, k=K):
    """First k items from a ranked list that the user has not already rated."""
    out = []
    for item in ranked_items:
        if item not in seen:
            out.append(item)
            if len(out) == k:
                break
    return out


def evaluate(recs, relevant, n_catalog, k=K):
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    hit = recall = ndcg = 0.0
    shown = set()
    for user, items in recs.items():
        rel = relevant[user]
        flags = np.array([i in rel for i in items], dtype=float)
        hits = flags.sum()
        hit += hits > 0
        recall += hits / len(rel)
        ideal = discounts[: min(k, len(rel))].sum()
        ndcg += (flags * discounts[: len(items)]).sum() / ideal
        shown.update(items)
    n = len(recs)
    return {
        "HitRate@10": hit / n,
        "Recall@10": recall / n,
        "NDCG@10": ndcg / n,
        "Coverage": len(shown) / n_catalog,
    }


def main():
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    catalog = train["movieId"].unique()
    rng = np.random.default_rng(SEED)

    # Users we can evaluate: known from train, and liked something in the validation period
    liked_val = val[(val["rating"] >= LIKED) & val["userId"].isin(train["userId"].unique())]
    eligible = liked_val["userId"].unique()
    users = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)
    relevant = {u: set(g) for u, g in liked_val[liked_val["userId"].isin(users)].groupby("userId")["movieId"]}
    seen = {u: set(g) for u, g in train[train["userId"].isin(users)].groupby("userId")["movieId"]}
    print(f"Evaluating on {len(users):,} users (out of {len(eligible):,} eligible)\n")

    # Item rankings, all computed from train only
    popular = train.groupby("movieId").size().sort_values(ascending=False).index.to_numpy()
    recent = train[train["timestamp"] >= RECENT_START].groupby("movieId").size().sort_values(ascending=False).index.to_numpy()
    stats = train.groupby("movieId")["rating"].agg(["mean", "size"])
    best = stats[stats["size"] >= MIN_RATINGS_FOR_BEST].sort_values("mean", ascending=False).index.to_numpy()

    results = {}
    results["Random"] = evaluate(
        {u: top_unseen(rng.choice(catalog, size=60, replace=False), seen[u]) for u in users}, relevant, len(catalog))
    results["Most popular (all time)"] = evaluate({u: top_unseen(popular, seen[u]) for u in users}, relevant, len(catalog))
    results["Popular recently (last 6 months of train)"] = evaluate(
        {u: top_unseen(recent, seen[u]) for u in users}, relevant, len(catalog))
    results[f"Best rated (min {MIN_RATINGS_FOR_BEST} ratings)"] = evaluate(
        {u: top_unseen(best, seen[u]) for u in users}, relevant, len(catalog))

    table = pd.DataFrame(results).T
    table["Coverage"] = (table["Coverage"] * 100).round(2).astype(str) + "%"
    for col in ["HitRate@10", "Recall@10", "NDCG@10"]:
        table[col] = table[col].round(4)
    print(table.to_string())


if __name__ == "__main__":
    main()