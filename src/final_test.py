"""The final test: run once on 2023, after every design decision is locked in.

Decisions made BEFORE looking at 2023:
  - Final ranker = gradient boosting on 17 features (all except the genre match).
  - Also reported: the "lean" ranker (movie features + list positions only), which the demo page will use.
  - Trained on all four cutoffs (2021-01-01 to 2022-07-01), the last of which ends 2022-12-31.

At the 2023-01-01 cutoff we gather candidates from ratings before 2023, then check which of them the
people really liked in January to June 2023. Run this script once and do not tune anything afterwards.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier

from baselines import K, LIKED, SEED, evaluate
from build_ranker_features import add_features
from build_ranker_table import build_snapshot, report
from interleave import blend
from train_ranker import FEATURES, ordered_lists

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

CUTOFF = "2023-01-01"
PERSON = ["user_n_ratings", "user_n_recent", "user_avg_rating", "user_like_rate", "days_since_last", "user_taste"]
FINAL_FEATURES = [f for f in FEATURES if f != "genre_affinity"]
LEAN_FEATURES = [f for f in FINAL_FEATURES if f not in PERSON]


def fit(train_df, features):
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
        l2_regularization=1.0, random_state=SEED,
    ).fit(train_df[features], train_df["label"])


def main():
    t0 = time.time()
    allr = pd.concat([pd.read_parquet(DATA / f"{name}.parquet") for name in ("train", "val", "test")],
                     ignore_index=True)
    movies = pd.read_parquet(DATA / "movies.parquet")

    # Candidates and labels for the 2023 cutoff (history = before 2023, labels = Jan to Jun 2023)
    snap = build_snapshot(allr, CUTOFF, np.random.default_rng(SEED))
    report(snap, CUTOFF + "  (test)")

    # Features, built exactly as for the training cutoffs
    release_year = pd.to_numeric(movies["title"].str.strip().str.extract(r"\((\d{4})\)\s*$")[0]) \
        .set_axis(movies["movieId"])
    genre_lists = movies["genres"].str.split("|")
    vocab = sorted({g for gs in genre_lists for g in gs if g != "(no genres listed)"})
    gidx = {g: i for i, g in enumerate(vocab)}
    r, c = [], []
    for row, gs in enumerate(genre_lists):
        for g in gs:
            if g in gidx:
                r.append(row)
                c.append(gidx[g])
    genre_matrix = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(movies), len(vocab)))
    movie_row = pd.Series(np.arange(len(movies)), index=movies["movieId"])
    test_df = add_features(snap, allr, CUTOFF, movies, release_year, genre_matrix, movie_row)
    test_df["score_b_rel"] = test_df["score_b"] / test_df.groupby("userId")["score_b"].transform("max")

    train_df = pd.read_parquet(DATA / "ranker_features.parquet")
    train_df["score_b_rel"] = train_df["score_b"] / train_df.groupby(["cutoff", "userId"])["score_b"].transform("max")
    print(f"\nTraining on {len(train_df):,} rows from {train_df['cutoff'].nunique()} cutoffs; "
          f"testing on {len(test_df):,} rows for {test_df['userId'].nunique():,} people ({time.time() - t0:.0f}s)")

    # Everyone's real likes in the 6 months after the cutoff
    T = int(pd.Timestamp(CUTOFF).timestamp())
    T_end = int((pd.Timestamp(CUTOFF) + pd.DateOffset(months=6)).timestamp())
    users = test_df["userId"].unique()
    window = allr[(allr["timestamp"] >= T) & (allr["timestamp"] < T_end)]
    liked = window[(window["rating"] >= LIKED) & window["userId"].isin(users)]
    relevant = {u: set(g) for u, g in liked.groupby("userId")["movieId"]}
    n_catalog = allr.loc[allr["timestamp"] < T, "movieId"].nunique()

    def top10(features):
        model = fit(train_df, features)
        scored = test_df[["userId", "movieId"]].assign(p=model.predict_proba(test_df[features])[:, 1])
        top = scored.sort_values(["userId", "p"], ascending=[True, False]).groupby("userId").head(K)
        return top.groupby("userId")["movieId"].apply(list).to_dict()

    list_a, list_b = ordered_lists(test_df, "rank_a"), ordered_lists(test_df, "rank_b")
    results = {
        "Recent popularity alone": evaluate({u: list_a.get(u, [])[:K] for u in users}, relevant, n_catalog),
        "Item-item CF alone": evaluate({u: list_b.get(u, [])[:K] for u in users}, relevant, n_catalog),
        "Simple mix (5 + 5)": evaluate({u: blend(list_a.get(u, []), list_b.get(u, []), 5) for u in users},
                                       relevant, n_catalog),
        "FINAL ranker (17 features)": evaluate(top10(FINAL_FEATURES), relevant, n_catalog),
        "Lean ranker (for the demo)": evaluate(top10(LEAN_FEATURES), relevant, n_catalog),
    }
    table = pd.DataFrame(results).T
    table["Coverage"] = (table["Coverage"] * 100).round(2).astype(str) + "%"
    for col in ["HitRate@10", "Recall@10", "NDCG@10"]:
        table[col] = table[col].round(4)
    print("\nFINAL TEST, January to June 2023")
    print()
    print(table.to_string())
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()