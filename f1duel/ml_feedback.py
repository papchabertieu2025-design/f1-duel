"""Checks added after the feedback on the sentence outline (November 2026).

importance  Feature importance in model A, the model used for the forecasts: each of its inputs is shuffled among the
            drivers of each race of 2020-2025 (10 repeats) and the loss of pair accuracy is its importance. Same method
            as f1duel.ml_importance for the random forest. Also the forest's built-in importance (share of the
            reduction in squared error), averaged over the six forests trained before each season of 2020-2025.
knn         k-nearest neighbours on the unseen races for several k (is k = 200 a special value?), the size of the
            training set at each step, and the 200 nearest past starts of the drivers of Sao Paulo 2026
            (is k = 200 still a local prediction?).
groups      The same shuffles for groups of features (race weekend, team form, driver form), and model A ordered by
            the score alone in 2026.
seasons     Model A against the grid, season by season.

Usage: python -m f1duel.ml_feedback [importance] [groups] [knn] [seasons]  ->  results/ml/feedback.json, results/ml/knn_neighbours.csv"""
import json
import sys

import numpy as np
import pandas as pd

from .ml_benchmark import CV_SEASONS, OUT, SEED, SPECS, TEST_SEASONS, X12, YEAR, fit_predict, load, pair_acc, race_metrics

PATH = OUT / "feedback.json"
A = "Softmax ranking (model A)"
GROUPS_A = {"grid": ["grid"], "quali_gap": ["quali_gap"], "practice_gap": ["practice_gap"], "team_points": ["car_perf"],
            "car_family": ["tier_top", "tier_unrel"]}
KS = (20, 50, 100, 200, 400)
REPEATS = 10


def save(key, value):
    out = json.load(open(PATH)) if PATH.exists() else {}
    out[key] = value
    json.dump(out, open(PATH, "w"), indent=1, default=float)


def importance(d):
    rng = np.random.default_rng(SEED)
    drops = {f: [] for f in GROUPS_A}
    right = pairs = 0
    builtin = []
    for y in TEST_SEASONS:
        tr, te = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
        prof, m = fit_predict(A, {"l2": 1.0}, tr, te)["model"]
        z = prof.transform(te).reset_index(drop=True)
        assert (z.driverId.to_numpy() == te.driverId.to_numpy()).all()
        base = race_metrics(te, -m.strength(z))
        right, pairs = right + int(base.right.sum()), pairs + int(base.pairs.sum())
        base = base.right.sum() / base.pairs.sum()
        groups = list(te.groupby("raceId").indices.values())
        for f, cols in GROUPS_A.items():
            for _ in range(REPEATS):
                x = z.copy()
                v = x[cols].to_numpy().copy()
                for idx in groups:
                    v[idx] = v[rng.permutation(idx)]
                x[cols] = v
                drops[f].append(100 * (base - pair_acc(te, -m.strength(x))))
        best = json.load(open(OUT / "model_random_forest.json"))["best"]
        rf = SPECS["Random forest"]["make"](best).fit(tr[X12], tr.y_pos)
        builtin.append(rf.feature_importances_)
        print(y, flush=True)
    save("modelA_permutation_pts", {f: float(np.mean(v)) for f, v in drops.items()})
    save("modelA_score_order_pair_acc_2020_2025", right / pairs)
    save("rf_builtin_importance", dict(zip(X12, np.mean(builtin, axis=0).tolist())))


def groups(d):
    """Same shuffles, several features at a time: the seven team statistics say almost the same thing, so shuffling one
    leaves the other six to the model. Shuffled together, they show what the car is worth."""
    rng = np.random.default_rng(SEED + 1)
    G_RF = {"weekend": ["grid", "quali_gap", "practice_gap"], "team": [f for f in X12 if f.startswith("team_")],
            "driver": ["drv_avg_finish", "drv_top10"]}
    G_A = {"weekend": ["grid", "quali_gap", "practice_gap"], "car": ["car_perf", "tier_top", "tier_unrel"]}
    assert sorted(sum(G_RF.values(), [])) == sorted(X12)
    drops_rf, drops_a = {g: [] for g in G_RF}, {g: [] for g in G_A}
    best = json.load(open(OUT / "model_random_forest.json"))["best"]
    rf_right = rf_pairs = 0
    for y in TEST_SEASONS:
        tr, te = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
        idxs = list(te.groupby("raceId").indices.values())
        rf = SPECS["Random forest"]["make"](best).fit(tr[X12], tr.y_pos)
        b = race_metrics(te, rf.predict(te[X12]))
        rf_right, rf_pairs = rf_right + int(b.right.sum()), rf_pairs + int(b.pairs.sum())
        base = b.right.sum() / b.pairs.sum()
        for g, cols in G_RF.items():
            for _ in range(5):
                x = te[X12].copy()
                v = x[cols].to_numpy().copy()
                for idx in idxs:
                    v[idx] = v[rng.permutation(idx)]
                x[cols] = v
                drops_rf[g].append(100 * (base - pair_acc(te, rf.predict(x))))
        prof, m = fit_predict(A, {"l2": 1.0}, tr, te)["model"]
        z = prof.transform(te).reset_index(drop=True)
        base = pair_acc(te, -m.strength(z))
        for g, cols in G_A.items():
            for _ in range(REPEATS):
                x = z.copy()
                v = x[cols].to_numpy().copy()
                for idx in idxs:
                    v[idx] = v[rng.permutation(idx)]
                x[cols] = v
                drops_a[g].append(100 * (base - pair_acc(te, -m.strength(x))))
        print(y, flush=True)
    save("rf_group_permutation_pts", {g: float(np.mean(v)) for g, v in drops_rf.items()})
    save("rf_pair_acc_2020_2025", rf_right / rf_pairs)
    save("modelA_group_permutation_pts", {g: float(np.mean(v)) for g, v in drops_a.items()})
    # model A in 2026, ordered by the score alone (no simulation), race by race
    r2 = p2 = 0
    for rnd in sorted(d[d.year == YEAR]["round"].unique()):
        past = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < rnd))].reset_index(drop=True)
        now = d[(d.year == YEAR) & (d["round"] == rnd)].reset_index(drop=True)
        mm = race_metrics(now, fit_predict(A, {"l2": 1.0}, past, now)["score"])
        r2, p2 = r2 + int(mm.right.sum()), p2 + int(mm.pairs.sum())
    save("modelA_score_order_pair_acc_2026", r2 / p2)


def knn(d):
    res = {}
    for k in KS:
        p = {"k": k, "p": 2}
        r1 = p1 = r2 = p2 = 0
        for y in TEST_SEASONS:
            tr, te = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
            m = race_metrics(te, fit_predict("KNN", p, tr, te)["score"])
            r1, p1 = r1 + int(m.right.sum()), p1 + int(m.pairs.sum())
        for rnd in sorted(d[d.year == YEAR]["round"].unique()):
            past = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < rnd))].reset_index(drop=True)
            now = d[(d.year == YEAR) & (d["round"] == rnd)].reset_index(drop=True)
            m = race_metrics(now, fit_predict("KNN", p, past, now)["score"])
            r2, p2 = r2 + int(m.right.sum()), p2 + int(m.pairs.sum())
        res[str(k)] = {"2020-2025": r1 / p1, "2026": r2 / p2}
        print(k, res[str(k)], flush=True)
    save("knn_by_k", res)
    cv = d[(d.year >= 2010) & (d.year <= 2019)]
    last = int(d[d.year == YEAR]["round"].max())
    save("train_sizes", {"cv": [int((cv.year != s).sum()) for s in CV_SEASONS],
                         "test1": [int((d.year < y).sum()) for y in TEST_SEASONS],
                         "test2": [int((d.year < YEAR).sum()), int(((d.year < YEAR) | ((d.year == YEAR) & (d["round"] < last))).sum())]})
    # the 200 nearest past starts of each driver of the last race in the data (Sao Paulo 2026)
    past = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < last))].reset_index(drop=True)
    now = d[(d.year == YEAR) & (d["round"] == last)].sort_values("grid").reset_index(drop=True)
    pipe = SPECS["KNN"]["make"]({"k": 200, "p": 2}).fit(past[X12], past.y_pos)
    nb = pipe[-1].kneighbors(pipe[0].transform(now[X12]), return_distance=False)
    rows = []
    for i, r in now.iterrows():
        g = past.grid.to_numpy(float)[nb[i]]
        rows.append({"driverId": r.driverId, "grid": float(r.grid), "team_points": float(r.team_points),
                     "nb_grid_min": float(g.min()), "nb_grid_p05": float(np.quantile(g, 0.05)), "nb_grid_median": float(np.median(g)),
                     "nb_grid_p95": float(np.quantile(g, 0.95)), "nb_grid_max": float(g.max()), "nb_grid_sd": float(g.std()),
                     "nb_team_points_mean": float(past.team_points.to_numpy(float)[nb[i]].mean()),
                     "prediction": float(past.y_pos.to_numpy(float)[nb[i]].mean())})
    used = np.unique(nb)
    save("neighbours", {"race": f"{YEAR} round {last}", "n_past": int(len(past)), "k": 200, "drivers": rows,
                        "grid_sd_all": float(past.grid.std()), "nb_grid_sd_mean": float(np.mean([r["nb_grid_sd"] for r in rows])),
                        "past_starts_used_by_any_driver": int(len(used))})
    keep = past[["year", "grid", "team_points", "quali_gap", "y_pos"]].copy()
    for i, r in now.iterrows():
        col = np.zeros(len(past), int)
        col[nb[i]] = 1
        keep["nb_" + r.driverId] = col
    keep.to_csv(OUT / "knn_neighbours.csv", index=False)


def seasons(d):
    a = pd.DataFrame(json.load(open(OUT / "model_softmax_ranking_model_a.json"))["per_race"])
    g = pd.DataFrame(json.load(open(OUT / "model_grid_rule.json"))["per_race"])
    out = {}
    for y in TEST_SEASONS + [YEAR]:
        x, z = a[a.year == y], g[g.year == y]
        out[str(y)] = {"races": int(len(x)), "A": float(x.right.sum() / x.pairs.sum()), "grid": float(z.right.sum() / z.pairs.sum()),
                       "scorers_A": float(x.scorers.mean()), "scorers_grid": float(z.scorers.mean())}
    save("by_season", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parts = sys.argv[1:] or ["importance", "groups", "knn", "seasons"]
    data = load()
    for part in parts:
        {"importance": importance, "groups": groups, "knn": knn, "seasons": seasons}[part](data)
    print(json.dumps({k: v for k, v in json.load(open(PATH)).items() if k not in ("neighbours",)}, indent=1))
