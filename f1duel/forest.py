"""Teacher's feedback, point 1: a random forest with feature importance.

Instead of choosing the features by hand (model A), a random forest receives every raw pre-race feature
and we look at which ones it relies on. Same evaluation as models A and B: share of driver pairs whose
order is predicted correctly.

  - Random forest regressor: target = finishing position (retired drivers placed at the back).
  - Hyper-parameters chosen by cross-validation grouped by season on 2014-2019 (never on test data).
  - Test 1: every 2026 race, re-trained before each round on all earlier races (as model A).
  - Test 2: seasons 2020-2025, each predicted by a forest trained on earlier seasons.
  - Feature importance: permutation importance on the test races = drop in pair accuracy when one
    feature is shuffled among the drivers of the same race (5 repeats).
  - A single decision tree of depth 3, for a readable picture.

Usage: python -m f1duel.forest  -> results/forest/summary.json, figures/11_forest_importance.png, figures/12_tree.png
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

from .data import ROOT, build

YEAR = 2026
RAW = ["grid", "quali_gap", "practice_gap", "team_points", "team_top10", "team_podium", "team_avg_finish",
       "team_avg_grid", "team_quali_gap", "team_mech_dnf", "drv_avg_finish", "drv_top10"]
LABELS = {"grid": "Grid position", "quali_gap": "Qualifying gap", "practice_gap": "Practice gap",
          "team_points": "Team points (last 5)", "team_top10": "Team top-10 rate", "team_podium": "Team podium rate",
          "team_avg_finish": "Team avg. finish", "team_avg_grid": "Team avg. grid", "team_quali_gap": "Team qualifying gap",
          "team_mech_dnf": "Team mech. failures (last 10)", "drv_avg_finish": "Driver avg. finish (last 5)",
          "drv_top10": "Driver top-10 rate (last 5)"}
OUT = ROOT / "results" / "forest"
SEED = 2026


def target(df):
    return df.finish_pos.fillna(df.n_starters).to_numpy()


def pair_accuracy(real, pred):
    """Share of pairs (i, j) ordered correctly; i predicted ahead if pred_i < pred_j. Pairs of two retired drivers dropped."""
    fin = np.nan_to_num(real, nan=99.0)
    i, j = np.triu_indices(len(fin), 1)
    keep = ~((fin[i] == 99) & (fin[j] == 99))
    i, j = i[keep], j[keep]
    return (pred[i] < pred[j]) == (fin[i] < fin[j])


def race_scores(df, pred):
    out = []
    for rid, idx in df.groupby("raceId").indices.items():
        r = pair_accuracy(df.finish_pos.to_numpy()[idx], pred[idx])
        out.append((rid, r.sum(), len(r)))
    return pd.DataFrame(out, columns=["raceId", "right", "pairs"])


def forest(params):
    return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, **params)


def tune(d):
    """Cross-validation grouped by season on 2014-2019 (6 folds), metric = pair accuracy."""
    cv = d[(d.year >= 2014) & (d.year <= 2019)].reset_index(drop=True)
    grid = [{"min_samples_leaf": l, "max_features": m} for l in (5, 20, 50) for m in (0.33, 0.66)]
    res = []
    for p in grid:
        right = pairs = 0
        for tr, te in GroupKFold(6).split(cv, groups=cv.year):
            m = forest(p).fit(cv.loc[tr, RAW], target(cv.loc[tr]))
            s = race_scores(cv.loc[te], m.predict(cv.loc[te, RAW]))
            right, pairs = right + s.right.sum(), pairs + s.pairs.sum()
        res.append({**p, "cv_pair_accuracy": right / pairs})
        print(p, round(right / pairs, 4))
    best = max(res, key=lambda r: r["cv_pair_accuracy"])
    return {k: best[k] for k in ("min_samples_leaf", "max_features")}, res


def permutation_importance(model, test, base, rng, repeats=5):
    """Drop in pair accuracy (points) when one feature is shuffled inside each race."""
    out = {}
    groups = test.groupby("raceId").indices
    for f in RAW:
        drops = []
        for _ in range(repeats):
            X = test[RAW].copy()
            col = X[f].to_numpy().copy()
            for idx in groups.values():
                col[idx] = col[rng.permutation(idx)]
            X[f] = col
            s = race_scores(test, model.predict(X))
            drops.append(100 * (base - s.right.sum() / s.pairs.sum()))
        out[f] = (float(np.mean(drops)), float(np.std(drops)))
    return out


def run():
    d = build()
    d = d.sort_values(["date", "raceId"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    params, cv = tune(d)
    print("best", params)

    # test 2: seasons 2020-2025 (season-ahead) + importance on these unseen seasons
    rng = np.random.default_rng(SEED)
    rows, imps = [], []
    for y in range(2020, 2026):
        tr, te = d[d.year < y], d[d.year == y].reset_index(drop=True)
        m = forest(params).fit(tr[RAW], target(tr))
        pred = m.predict(te[RAW])
        s = race_scores(te, pred)
        s["year"] = y
        rows.append(s)
        base = s.right.sum() / s.pairs.sum()
        imps.append(permutation_importance(m, te, base, rng))
    past = pd.concat(rows)
    imp = {f: float(np.mean([i[f][0] for i in imps])) for f in RAW}

    # test 1: 2026, re-trained before every round
    r26 = []
    for rnd in sorted(d[d.year == YEAR]["round"].unique()):
        tr = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < rnd))]
        te = d[(d.year == YEAR) & (d["round"] == rnd)].reset_index(drop=True)
        m = forest(params).fit(tr[RAW], target(tr))
        s = race_scores(te, m.predict(te[RAW]))
        s["round"] = rnd
        r26.append(s)
    r26 = pd.concat(r26)
    mc = pd.DataFrame(json.load(open(ROOT / "results" / "montecarlo" / "summary.json"))["races"])
    r26 = r26.merge(mc[["round", "grand_prix", "duels_A", "duels_B", "pairs"]], on="round", suffixes=("", "_mc"))
    r26["duels_RF"] = r26.right / r26.pairs
    assert (r26.pairs == r26.pairs_mc).all()

    # one readable tree (depth 3) on all races before 2026
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=SEED).fit(d[d.year < YEAR][RAW], target(d[d.year < YEAR]))
    impurity = dict(zip(RAW, forest(params).fit(d[d.year < YEAR][RAW], target(d[d.year < YEAR])).feature_importances_.round(4).tolist()))

    tot = r26.pairs.sum()
    S = {"params": params, "cv": cv,
         "past_2020_2025": {"races": int(len(past)), "pair_accuracy": float(past.right.sum() / past.pairs.sum())},
         "season_2026": {"races": int(len(r26)),
                         "RF": float((r26.duels_RF * r26.pairs).sum() / tot), "A": float((r26.duels_A * r26.pairs).sum() / tot),
                         "B": float((r26.duels_B * r26.pairs).sum() / tot),
                         "RF_beats_B": int((r26.duels_RF > r26.duels_B).sum()), "RF_beats_A": int((r26.duels_RF > r26.duels_A).sum())},
         "permutation_importance_pts": dict(sorted(imp.items(), key=lambda kv: -kv[1])),
         "impurity_importance": dict(sorted(impurity.items(), key=lambda kv: -kv[1])),
         "per_race_2026": r26[["round", "grand_prix", "duels_A", "duels_B", "duels_RF"]].round(4).to_dict("records")}
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    figures(S, tree)
    print(json.dumps({k: S[k] for k in ("params", "past_2020_2025", "season_2026", "permutation_importance_pts")}, indent=1))


def figures(S, tree):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    imp = pd.Series(S["permutation_importance_pts"]).sort_values()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    cols = ["#2a6fdb" if f in ("grid", "quali_gap", "practice_gap", "team_points", "team_mech_dnf") else "#9bb6e8" for f in imp.index]
    ax.barh([LABELS[f] for f in imp.index], imp.values, color=cols, height=0.7)
    for y, v in enumerate(imp.values):
        ax.text(v + 0.05, y, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_xlabel("Loss of pair accuracy when shuffled (points)")
    ax.tick_params(axis="y", labelsize=7.8)
    ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures" / "11_forest_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    plot_tree(tree, feature_names=[LABELS[f] for f in RAW], filled=True, rounded=True, impurity=False,
              precision=1, fontsize=6, ax=ax, proportion=False)
    fig.savefig(ROOT / "figures" / "12_tree.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
