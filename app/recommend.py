"""The recommender behind the demo page.

Two lists of candidates (what is popular right now, and movies similar to the picks),
then a trained ranker (the "lean ranker") decides the final order.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

N_CANDIDATES = 50


class Recommender:
    def __init__(self, app_data):
        app_data = Path(app_data)
        self.movies = pd.read_parquet(app_data / "movies_table.parquet").set_index("movieId", drop=False)
        bundle = joblib.load(app_data / "lean_ranker.joblib")
        self.model, self.features = bundle["model"], bundle["features"]
        with open(app_data / "walkthroughs.json") as f:
            walk = json.load(f)
        self.people, self.meta = walk["people"], walk["meta"]

        nb = pd.read_parquet(app_data / "neighbors.parquet")
        nb = nb[nb["movieId"].isin(self.movies.index) & nb["neighbor"].isin(self.movies.index)]
        self.neighbors = {m: (g["neighbor"].to_numpy(), g["similarity"].to_numpy())
                          for m, g in nb.groupby("movieId")}
        self.popular_order = self.movies.sort_values("recent_rank")["movieId"].to_numpy()
        self.title_to_id = {t: m for m, t in self.movies["title"].items()}
        self.titles = sorted(self.title_to_id)

    def ids(self, titles):
        return [self.title_to_id[t] for t in titles if t in self.title_to_id]

    def popular(self, exclude=(), k=10):
        ex = set(exclude)
        return [m for m in self.popular_order if m not in ex][:k]

    def _scores(self, picks):
        """Add up the similarity of every neighbour of the picks. Returns {movie: (score, best_pick)}."""
        total, best = {}, {}
        for p in picks:
            if p not in self.neighbors:
                continue
            ids, sims = self.neighbors[p]
            for m, s in zip(ids, sims):
                if m in picks:
                    continue
                total[m] = total.get(m, 0.0) + float(s)
                if s > best.get(m, (0, None))[0]:
                    best[m] = (float(s), p)
        return {m: (total[m], best[m][1]) for m in total}

    def similar(self, picks, k=10):
        sc = self._scores(picks)
        return [m for m, _ in sorted(sc.items(), key=lambda x: -x[1][0])[:k]]

    def recommend(self, picks, k=10):
        picks = list(picks)
        if not picks:
            return pd.DataFrame(columns=["title", "genres", "because"])
        pop = self.popular(picks, N_CANDIDATES)
        sc = self._scores(picks)
        cf = [m for m, _ in sorted(sc.items(), key=lambda x: -x[1][0])[:N_CANDIDATES]]
        cand = list(dict.fromkeys(pop + cf))
        rank_a = {m: i + 1 for i, m in enumerate(pop)}
        rank_b = {m: i + 1 for i, m in enumerate(cf)}
        top_b = max([sc[m][0] for m in cf], default=0) or 1.0

        df = self.movies.loc[cand].copy()
        df["rank_a"] = [rank_a.get(m, np.nan) for m in cand]
        df["rank_b"] = [rank_b.get(m, np.nan) for m in cand]
        df["score_b_rel"] = [sc[m][0] / top_b if m in rank_b else np.nan for m in cand]
        df["in_a"] = df["rank_a"].notna().astype(int)
        df["in_b"] = df["rank_b"].notna().astype(int)
        df["p"] = self.model.predict_proba(df[self.features])[:, 1]
        df = df.sort_values("p", ascending=False).head(k)

        def because(m):
            if m in rank_b:
                t = self.movies.loc[sc[m][1], "title"]
                return f"Similar to {t}" + (" and popular right now" if m in rank_a else "")
            return "Popular right now"

        df["because"] = [because(m) for m in df["movieId"]]
        return df[["title", "genres", "because"]].reset_index(drop=True)