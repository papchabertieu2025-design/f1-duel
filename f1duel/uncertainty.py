"""How sure are the comparisons? Bootstrap over races, and the check of the track rule on later races.

  gain         95% interval of a difference in pair accuracy when the races are redrawn at random, with replacement,
               10,000 times (the pairs of a race always stay together): model A minus the grid, each other model
               minus the grid and minus model A, in each test, and model A minus the grid over the 310 replayed races.
  track_rule   the choice of a forecast for each track made with the races of 2011-2019 only, applied to 2020-2025:
               strict = the rule of the report (the grid where its advantage is clear at the 5% level);
               loose  = the better forecast on average on each track with at least three races (as f1duel.choose).
  monaco       the races at Monaco after 2019, which no choice made on 2011-2019 has seen.

It reads results files only (f1duel.ml_benchmark, f1duel.choose) and takes a few seconds.
Usage: python -m f1duel.uncertainty   ->   results/ml/uncertainty.json
"""
import json

import numpy as np
import pandas as pd

from .data import ROOT
from .ml_benchmark import OUT

DRAWS = 10_000
SEED = 20261130
MIN_RACES = 3
A = "softmax_ranking_model_a"
OTHERS = {"Logistic regression": "logistic_regression", "KNN": "knn", "Decision tree": "decision_tree", "Random forest": "random_forest"}
DROPPED = {"Linear regression": "linear_regression", "Ridge": "ridge", "Lasso": "lasso", "Gradient boosting": "gradient_boosting",
           "Kernel ridge (RBF)": "kernel_ridge_rbf", "Neural network (MLP)": "neural_network_mlp"}


def per_race(slug):
    return pd.DataFrame(json.load(open(OUT / f"model_{slug}.json"))["per_race"]).set_index("raceId")


def interval(right_x, right_y, pairs, rng):
    """Difference in pooled pair accuracy (percentage points) and its 95% bootstrap interval over races."""
    x, y, n = np.asarray(right_x, float), np.asarray(right_y, float), np.asarray(pairs, float)
    idx = rng.integers(0, len(n), (DRAWS, len(n)))
    d = 100 * (x[idx].sum(1) - y[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"gain": float(100 * (x.sum() - y.sum()) / n.sum()), "low": float(lo), "high": float(hi), "races": int(len(n))}


def gains(rng):
    a, g = per_race(A), per_race("grid_rule")
    out = {}
    for t in ("2020-2025", "2026"):
        at = a[a.test == t]
        gt = g[g.test == t].reindex(at.index)
        assert (at.pairs == gt.pairs).all()
        block = {"A_minus_grid": interval(at.right, gt.right, at.pairs, rng), "minus_grid": {}, "minus_A": {}}
        for name, slug in {**OTHERS, **DROPPED}.items():
            m = per_race(slug)
            mt = m[m.test == t].reindex(at.index)
            block["minus_grid"][name] = interval(mt.right, gt.right, at.pairs, rng)
            block["minus_A"][name] = interval(mt.right, at.right, at.pairs, rng)
        block["dropped_models_pair_acc"] = {}
        for name, slug in DROPPED.items():
            m = per_race(slug)
            mt = m[m.test == t]
            block["dropped_models_pair_acc"][name] = float(mt.right.sum() / mt.pairs.sum())
        out[t] = block
    B = pd.read_csv(ROOT / "results" / "choose" / "backtest_races.csv")
    H = B[B.year <= 2025]
    out["replay_2011_2025"] = interval(H.right_A, H.right_B, H.pairs, rng)
    return out


def classify(H, rng, draws=200_000):
    """As f1duel.grid_dependence: a track is grid-dependent if the 95% bootstrap interval of its mean gain is below zero."""
    rows = {}
    for c, g in H.groupby("circuitId"):
        if len(g) < MIN_RACES:
            continue
        x = 100 * (g.duels_A - g.duels_B).to_numpy()
        m = x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
        lo, hi = np.percentile(m, [2.5, 97.5])
        rows[c] = {"races": int(len(x)), "grid_better": int((x < 0).sum()), "A_better": int((x > 0).sum()), "gain": float(x.mean()),
                   "low": float(lo), "high": float(hi),
                   "class": "grid-dependent" if hi < 0 else ("model-friendly" if lo > 0 else "neutral")}
    return rows


def track_rule(rng):
    B = pd.read_csv(ROOT / "results" / "choose" / "backtest_races.csv")
    past, later = B[B.year <= 2019], B[(B.year >= 2020) & (B.year <= 2025)].copy()
    cls = classify(past, rng)
    strict = sorted(c for c, r in cls.items() if r["class"] == "grid-dependent")
    loose = sorted(c for c, r in cls.items() if r["gain"] < 0)
    tot = later.pairs.sum()
    out = {"built_on": "2011-2019", "applied_to": "2020-2025", "races": int(len(later)),
           "always_A": float(later.right_A.sum() / tot), "always_grid": float(later.right_B.sum() / tot),
           "classes_2011_2019": pd.Series([r["class"] for r in cls.values()]).value_counts().to_dict(),
           "monaco_2011_2019": cls["monaco"], "mexico_2011_2019": cls["mexico-city"]}
    for name, tracks in (("strict", strict), ("loose", loose)):
        use_b = later.circuitId.isin(tracks)
        right = np.where(use_b, later.right_B, later.right_A)
        rec = {"tracks_using_grid": tracks, "races_using_grid": int(use_b.sum()), "score": float(right.sum() / tot),
               "minus_A": interval(right, later.right_A, later.pairs, rng), "by_track": {}}
        for c in tracks:
            g = later[later.circuitId == c]
            rec["by_track"][c] = {"races": int(len(g)), "grid_better": int((g.duels_B > g.duels_A).sum()), "A_better": int((g.duels_A > g.duels_B).sum())}
        out[name] = rec
    return out


def monaco():
    B = pd.read_csv(ROOT / "results" / "choose" / "backtest_races.csv")
    g = B[(B.circuitId == "monaco") & (B.year >= 2020)]
    return {"years": [int(y) for y in g.year], "races": int(len(g)), "grid_better": int((g.duels_B > g.duels_A).sum())}


def run():
    rng = np.random.default_rng(SEED)
    out = {"draws": DRAWS, "seed": SEED, "gain": gains(rng), "track_rule": track_rule(rng), "monaco_after_2019": monaco()}
    json.dump(out, open(OUT / "uncertainty.json", "w"), indent=1, default=float)
    f = lambda r: f"{r['gain']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]"
    for t in ("2020-2025", "2026"):
        b = out["gain"][t]
        print(t, "A - grid", f(b["A_minus_grid"]), "|", {k: f(v) for k, v in b["minus_A"].items() if k in OTHERS})
        print("   dropped models", {k: round(100 * v, 1) for k, v in b["dropped_models_pair_acc"].items()})
    print("replay", f(out["gain"]["replay_2011_2025"]))
    tr = out["track_rule"]
    print("track rule:", {k: (tr[k]["tracks_using_grid"], round(100 * tr[k]["score"], 2), f(tr[k]["minus_A"]), tr[k]["by_track"]) for k in ("strict", "loose")})
    print("monaco 2011-2019", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tr["monaco_2011_2019"].items()}, "| after 2019", out["monaco_after_2019"])
    print("mexico 2011-2019", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tr["mexico_2011_2019"].items()})


if __name__ == "__main__":
    run()
