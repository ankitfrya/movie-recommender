"""Step 3 of the two-stage recommender: train the ranker and see if it beats the simple methods.

Training data: the three earlier cutoffs (2021-01-01, 2021-07-01, 2022-01-01).
Validation:    the 2022-07-01 cutoff, the same people and period as every earlier experiment.
The 2023 test data is never touched.

The ranker is a gradient boosting model that predicts, for each (person, candidate movie), the chance
the person will like it. Each person's 10 suggestions are their 10 highest-scoring candidates.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

from baselines import K, LIKED, SEED, evaluate
from interleave import blend

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

VALIDATION_CUTOFF = "2022-07-01"
FEATURES = [
    "pop_all", "pop_recent", "recent_share", "movie_avg_rating", "movie_like_rate", "movie_age",
    "user_n_ratings", "user_n_recent", "user_avg_rating", "user_like_rate", "days_since_last", "user_taste",
    "genre_affinity", "rank_a", "rank_b", "score_b_rel", "in_a", "in_b",
]


def ordered_lists(df, rank_col):
    """For each person, their candidate movies from one source, best first."""
    d = df[df[rank_col].notna()].sort_values(["userId", rank_col])
    return d.groupby("userId")["movieId"].apply(list).to_dict()


def main():
    t0 = time.time()
    df = pd.read_parquet(DATA / "ranker_features.parquet")
    # The raw CF score is not comparable between people, so compare it with that person's own best score
    df["score_b_rel"] = df["score_b"] / df.groupby(["cutoff", "userId"])["score_b"].transform("max")
    train_df = df[df["cutoff"] < VALIDATION_CUTOFF]
    val_df = df[df["cutoff"] == VALIDATION_CUTOFF].copy()
    print(f"Training rows: {len(train_df):,} ({100 * train_df['label'].mean():.1f}% liked) | "
          f"validation rows: {len(val_df):,} for {val_df['userId'].nunique():,} people")

    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
        l2_regularization=1.0, random_state=SEED,
    )
    model.fit(train_df[FEATURES], train_df["label"])
    val_df["p"] = model.predict_proba(val_df[FEATURES])[:, 1]
    print(f"Trained ({time.time() - t0:.0f}s). Validation ROC AUC: {roc_auc_score(val_df['label'], val_df['p']):.3f} "
          f"(0.5 = guessing)")

    # Same scoring as every earlier experiment
    val = pd.read_parquet(DATA / "val.parquet")
    users = val_df["userId"].unique()
    liked = val[(val["rating"] >= LIKED) & val["userId"].isin(users)]
    relevant = {u: set(g) for u, g in liked.groupby("userId")["movieId"]}
    n_catalog = pd.read_parquet(DATA / "train.parquet", columns=["movieId"])["movieId"].nunique()

    list_a, list_b = ordered_lists(val_df, "rank_a"), ordered_lists(val_df, "rank_b")
    top = val_df.sort_values(["userId", "p"], ascending=[True, False]).groupby("userId").head(K)
    results = {
        "Recent popularity alone": evaluate({u: list_a.get(u, [])[:K] for u in users}, relevant, n_catalog),
        "Item-item CF alone": evaluate({u: list_b.get(u, [])[:K] for u in users}, relevant, n_catalog),
        "Simple mix (5 + 5)": evaluate({u: blend(list_a.get(u, []), list_b.get(u, []), 5) for u in users},
                                       relevant, n_catalog),
        "Ranker (gradient boosting)": evaluate(top.groupby("userId")["movieId"].apply(list).to_dict(),
                                               relevant, n_catalog),
    }
    table = pd.DataFrame(results).T
    table["Coverage"] = (table["Coverage"] * 100).round(2).astype(str) + "%"
    for col in ["HitRate@10", "Recall@10", "NDCG@10"]:
        table[col] = table[col].round(4)
    print()
    print(table.to_string())

    # Which features does the model lean on? Shuffle one feature at a time and see how much the score drops.
    sample = val_df.sample(min(60_000, len(val_df)), random_state=SEED)
    imp = permutation_importance(model, sample[FEATURES], sample["label"], scoring="average_precision",
                                 n_repeats=3, random_state=SEED)
    order = np.argsort(-imp.importances_mean)
    print("\nMost important features (drop in score when the feature is shuffled):")
    for i in order[:10]:
        print(f"  {FEATURES[i]:<18} {imp.importances_mean[i]:.4f}")
    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()