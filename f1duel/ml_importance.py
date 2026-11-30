"""Permutation importance of the benchmark's random forest (best CV settings) on the unseen seasons 2020-2025.
A feature is shuffled among the drivers of each race; the loss of pair accuracy is its importance (5 repeats).
Also the standardised coefficients of the linear regression trained on 2010-2019.
Usage: python -m f1duel.ml_importance -> results/ml/importance.json"""
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from .ml_benchmark import OUT, SEED, X12, load, race_metrics


def run():
    d = load()
    best = json.load(open(OUT / "model_random_forest.json"))["best"]
    rng = np.random.default_rng(SEED)
    drops = {f: [] for f in X12}
    for y in range(2020, 2026):
        tr, te = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=best["leaf"], max_features=best["mf"], n_jobs=-1,
                                  random_state=SEED).fit(tr[X12], tr.y_pos)
        base = race_metrics(te, m.predict(te[X12]))
        base = base.right.sum() / base.pairs.sum()
        groups = list(te.groupby("raceId").indices.values())
        for f in X12:
            for _ in range(5):
                X = te[X12].copy()
                col = X[f].to_numpy().copy()
                for idx in groups:
                    col[idx] = col[rng.permutation(idx)]
                X[f] = col
                s = race_metrics(te, m.predict(X))
                drops[f].append(100 * (base - s.right.sum() / s.pairs.sum()))
        print(y, flush=True)
    cv = d[(d.year >= 2010) & (d.year <= 2019)]
    sc = StandardScaler().fit(cv[X12])
    lr = LinearRegression().fit(sc.transform(cv[X12]), cv.y_pos)
    out = {"rf_params": best, "rf_permutation_pts": {f: float(np.mean(v)) for f, v in drops.items()},
           "linear_std_coef": dict(zip(X12, lr.coef_.tolist()))}
    json.dump(out, open(OUT / "importance.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    run()
