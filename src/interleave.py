"""Can we beat both methods by mixing their suggestions?

Method A = recent popularity baseline; Method B = item-based collaborative filtering
(similarity learned from the last 2 years of likes). Each person's final list of 10 takes
some suggestions from A and the rest from B, skipping duplicates and anything already rated.
Scored on the validation period only.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from baselines import K, LIKED, N_USERS, RECENT_START, SEED, evaluate, top_unseen
from hybrid import BATCH, N_ITEMS, SIM_START, likes_matrix, similarity_from

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
DEPTH = 30   # how far down each method's list we look when filling gaps left by duplicates


def blend(list_a, list_b, n_a, k=K):
    """k items: n_a from A and k - n_a from B, alternating in proportion, no duplicates."""
    quota = {"a": n_a, "b": k - n_a}
    lists = {"a": list(list_a), "b": list(list_b)}
    pos = {"a": 0, "b": 0}
    taken = {"a": 0, "b": 0}
    out, used = [], set()

    def next_item(s):
        while pos[s] < len(lists[s]):
            item = lists[s][pos[s]]
            pos[s] += 1
            if item not in used:
                return item
        return None

    while len(out) < k:
        order = [s for s in ("a", "b") if taken[s] < quota[s]]
        order.sort(key=lambda s: taken[s] / quota[s])          # whoever is furthest behind goes next
        order += [s for s in ("a", "b") if s not in order]     # fall back if a list runs out
        item = None
        for s in order:
            item = next_item(s)
            if item is not None:
                taken[s] += 1
                break
        if item is None:
            break
        used.add(item)
        out.append(item)
    return out


def main():
    t0 = time.time()
    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "val.parquet")
    catalog = train["movieId"].unique()
    rng = np.random.default_rng(SEED)

    # Same evaluation users as the earlier scripts
    liked_val = val[(val["rating"] >= LIKED) & val["userId"].isin(train["userId"].unique())]
    eligible = liked_val["userId"].unique()
    users = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)
    relevant = {u: set(g) for u, g in liked_val[liked_val["userId"].isin(users)].groupby("userId")["movieId"]}
    seen_all = {u: set(g) for u, g in train[train["userId"].isin(users)].groupby("userId")["movieId"]}
    print(f"Evaluating on {len(users):,} users")

    # Method A: recent popularity (deep list, so gaps can be filled)
    recent_counts = train[train["timestamp"] >= RECENT_START].groupby("movieId").size()
    recent_ranked = recent_counts.sort_values(ascending=False).index.to_numpy()
    list_a = {u: top_unseen(recent_ranked, seen_all[u], k=DEPTH) for u in users}

    # Method B: item-based collaborative filtering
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

    list_b = {}
    for start in range(0, len(users), BATCH):
        sl = slice(start, start + BATCH)
        scores = np.asarray(X_eval[sl] @ S)
        scores[Seen[sl].toarray() > 0] = -np.inf
        top = np.argpartition(-scores, DEPTH, axis=1)[:, :DEPTH]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        top_scores = np.take_along_axis(top_scores, order, axis=1)
        for j, u in enumerate(users[sl]):
            list_b[u] = [items[i] for i, s in zip(top[j], top_scores[j]) if np.isfinite(s)]

    results = {}
    for label, n_a in [("A alone (recent popularity)", 10), ("7 from A + 3 from B", 7),
                       ("5 from A + 5 from B", 5), ("3 from A + 7 from B", 3), ("B alone (item-item CF)", 0)]:
        recs = {u: blend(list_a[u], list_b[u], n_a) for u in users}
        results[label] = evaluate(recs, relevant, len(catalog))

    table = pd.DataFrame(results).T
    table["Coverage"] = (table["Coverage"] * 100).round(2).astype(str) + "%"
    for col in ["HitRate@10", "Recall@10", "NDCG@10"]:
        table[col] = table[col].round(4)
    print()
    print(table.to_string())
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()