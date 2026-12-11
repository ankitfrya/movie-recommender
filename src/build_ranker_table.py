"""Step 1 of the two-stage recommender: build the table the ranker will learn from.

We replay the past at several "cutoff" dates. At each cutoff, using only ratings from BEFORE it:
  - Stage 1 gathers up to 100 candidate movies per person (50 from recent popularity,
    50 from item-item collaborative filtering).
  - The label says whether the person went on to like that movie in the 6 months AFTER the cutoff.

The last cutoff (2022-07-01) is our validation period, exactly as in the earlier experiments.
The 2023 test data is never loaded.

Output: data/processed/ranker_candidates.parquet (one row per person-and-candidate-movie).
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from baselines import LIKED, SEED, top_unseen
from hybrid import BATCH, N_ITEMS, likes_matrix, similarity_from

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

DEPTH = 50                 # candidates taken from each source
MAX_USERS = 15_000         # people sampled per cutoff
CUTOFFS = ["2021-01-01", "2021-07-01", "2022-01-01", "2022-07-01"]   # the last one is validation
WINDOW_MONTHS = 6


def ts(date):
    return int(pd.Timestamp(date).timestamp())


def build_snapshot(allr, cutoff, rng):
    start = pd.Timestamp(cutoff)
    T, T_end = ts(start), ts(start + pd.DateOffset(months=WINDOW_MONTHS))
    recent_start, sim_start = ts(start - pd.DateOffset(months=6)), ts(start - pd.DateOffset(years=2))

    hist = allr[allr["timestamp"] < T]                                   # what was known at the cutoff
    window = allr[(allr["timestamp"] >= T) & (allr["timestamp"] < T_end)]  # what happened next
    known = hist["userId"].unique()

    liked_win = window[(window["rating"] >= LIKED) & window["userId"].isin(known)]
    eligible = liked_win["userId"].unique()
    users = rng.choice(eligible, size=min(MAX_USERS, len(eligible)), replace=False)
    relevant = {u: set(g) for u, g in liked_win[liked_win["userId"].isin(users)].groupby("userId")["movieId"]}
    seen_all = {u: set(g) for u, g in hist[hist["userId"].isin(users)].groupby("userId")["movieId"]}

    # Source A: recent popularity
    recent_counts = hist[hist["timestamp"] >= recent_start].groupby("movieId").size()
    recent_ranked = recent_counts.sort_values(ascending=False).index.to_numpy()
    list_a = {u: top_unseen(recent_ranked, seen_all[u], k=DEPTH) for u in users}

    # Source B: item-item collaborative filtering (similarity from the 2 years before the cutoff)
    counts = hist.groupby("movieId").size()
    items = counts.nlargest(N_ITEMS).index.to_numpy()
    n_items = len(items)
    item_pos = pd.Series(np.arange(n_items), index=items)
    user_pos = pd.Series(np.arange(len(known)), index=known)
    cand = hist[hist["movieId"].isin(items)]
    liked = cand[cand["rating"] >= LIKED]

    def matrix(df):
        return likes_matrix(df, user_pos, item_pos, len(known), n_items)

    X_eval = matrix(liked)[user_pos[users].to_numpy()]
    ev = cand[cand["userId"].isin(users)]
    row_of = pd.Series(np.arange(len(users)), index=users)
    Seen = sparse.csr_matrix(
        (np.ones(len(ev), dtype=np.float32),
         (ev["userId"].map(row_of).to_numpy(), ev["movieId"].map(item_pos).to_numpy())),
        shape=(len(users), n_items),
    )
    S = similarity_from(matrix(liked[liked["timestamp"] >= sim_start]), n_items)

    list_b = {}
    for s0 in range(0, len(users), BATCH):
        sl = slice(s0, s0 + BATCH)
        scores = np.asarray(X_eval[sl] @ S)
        scores[Seen[sl].toarray() > 0] = -np.inf
        top = np.argpartition(-scores, DEPTH, axis=1)[:, :DEPTH]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        top_scores = np.take_along_axis(top_scores, order, axis=1)
        for j, u in enumerate(users[sl]):
            list_b[u] = [(int(items[i]), float(s)) for i, s in zip(top[j], top_scores[j]) if s > 0]

    # One row per (person, candidate movie)
    records = []
    for u in users:
        found = {}
        for r, m in enumerate(list_a[u], 1):
            found[int(m)] = [r, np.nan, np.nan]
        for r, (m, s) in enumerate(list_b[u], 1):
            rec = found.setdefault(m, [np.nan, np.nan, np.nan])
            rec[1], rec[2] = r, s
        rel = relevant[u]
        for m, (ra, rb, sb) in found.items():
            records.append((cutoff, int(u), m, int(m in rel), ra, rb, sb))
    return pd.DataFrame.from_records(
        records, columns=["cutoff", "userId", "movieId", "label", "rank_a", "rank_b", "score_b"])


def report(df, cutoff):
    per_user = df.groupby("userId")
    any_pos = per_user["label"].max()
    in_a = df[df["rank_a"].notna()].groupby("userId")["label"].max().reindex(any_pos.index).fillna(0)
    in_b = df[df["rank_b"].notna()].groupby("userId")["label"].max().reindex(any_pos.index).fillna(0)
    top10_a = df[df["rank_a"] <= 10].groupby("userId")["label"].max().reindex(any_pos.index).fillna(0)
    top10_b = df[df["rank_b"] <= 10].groupby("userId")["label"].max().reindex(any_pos.index).fillna(0)
    print(f"\n{cutoff}: {df['userId'].nunique():,} people, {len(df):,} rows "
          f"({len(df) / df['userId'].nunique():.0f} candidates each), "
          f"{100 * df['label'].mean():.1f}% of candidates were liked later")
    print(f"   people with at least one liked movie among all their candidates: {100 * any_pos.mean():.1f}%"
          f"   <- the ceiling for any ranker")
    print(f"   ...among the 50 recent-popularity candidates: {100 * in_a.mean():.1f}%"
          f"   | among the 50 CF candidates: {100 * in_b.mean():.1f}%")
    print(f"   check, hit rate of the top 10 alone:  recent popularity {100 * top10_a.mean():.1f}%"
          f"   | item-item CF {100 * top10_b.mean():.1f}%")


def main():
    t0 = time.time()
    allr = pd.concat([pd.read_parquet(DATA / "train.parquet"), pd.read_parquet(DATA / "val.parquet")],
                     ignore_index=True)
    rng = np.random.default_rng(SEED)
    parts = []
    for cutoff in CUTOFFS:
        df = build_snapshot(allr, cutoff, rng)
        report(df, cutoff + ("  (validation)" if cutoff == CUTOFFS[-1] else ""))
        parts.append(df)
        print(f"   done ({time.time() - t0:.0f}s)")
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(DATA / "ranker_candidates.parquet", index=False)
    print(f"\nSaved {len(out):,} rows to {DATA / 'ranker_candidates.parquet'}")


if __name__ == "__main__":
    main()