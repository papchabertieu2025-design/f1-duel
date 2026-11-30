"""Machine-learning benchmark: every model family of the course on the same task, data and protocol.

Task      Before a Grand Prix, predict the finishing order. Every model gives each driver a score; the score
          ranks the drivers. Main metric: pair accuracy = share of driver pairs put in the right order
          (pairs where both drivers retired are dropped). Also: points scorers named (precision of the ten best
          scores), ROC AUC for a top-ten finish, RMSE / MAE / R^2 of the finishing position.
Data      One row per driver and race, 2010 to the last race run. 12 pre-race features (all known before the
          start); target = finishing position, retired drivers placed last (and top-ten finish for the classifier).
Protocol  (1) Hyper-parameters chosen by leave-one-season-out cross-validation on 2014-2019 (pair accuracy).
          (2) Test 1: each season 2020-2025 predicted by a model trained on all earlier seasons.
          (3) Test 2: each 2026 race predicted by a model re-trained on all earlier races.
Models    grid rule (baseline) | linear regression, Ridge, Lasso | logistic regression | softmax ranking
          (model A, with k-means car families, simulated 10,000 times on the tests) | KNN | decision tree |
          random forest | gradient boosting | kernel ridge regression (RBF) | neural network (MLP)

Usage:  python -m f1duel.ml_benchmark run "Ridge,Lasso"   (one group of models; results cached per model)
        python -m f1duel.ml_benchmark extras               (PCA, k-means diagnostics, Lasso path, boosting curve)
        python -m f1duel.ml_benchmark summary              (results/ml/summary.json)
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge, lasso_path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, silhouette_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .data import ROOT, TEAM_STATS, build
from .model import CarProfile
from .montecarlo import FEAT_A, OrderModel, ahead_from_sims, duel_right, simulate, summarise_sims

X12 = ["grid", "quali_gap", "practice_gap", "team_points", "team_top10", "team_podium", "team_avg_finish",
       "team_avg_grid", "team_quali_gap", "team_mech_dnf", "drv_avg_finish", "drv_top10"]
OUT = ROOT / "results" / "ml"
CV_SEASONS = list(range(2014, 2020))
TEST_SEASONS = list(range(2020, 2026))
YEAR = 2026
SEED = 2026
KRR_MAX_ROWS = 4000          # kernel methods cost O(n^3): train on the most recent 4,000 starts


def std(model):
    return make_pipeline(StandardScaler(), model)


class Budget(Exception):
    pass


class Units:
    """Results of each unit of work (one CV fold, one test season or race) saved as soon as computed,
    so a long run can be stopped and resumed (python -m f1duel.ml_benchmark run ... again)."""

    def __init__(self, slug, seconds):
        self.path = OUT / f"partial_{slug}.json"
        self.d = json.load(open(self.path)) if self.path.exists() else {}
        self.t0, self.seconds = time.time(), seconds

    def get(self, key):
        return self.d.get(key)

    def put(self, key, value):
        self.d[key] = value
        json.dump(self.d, open(self.path, "w"), default=float)

    def check(self):
        if self.seconds and time.time() - self.t0 > self.seconds:
            raise Budget()


SPECS = {
    "Grid rule": {"family": "Baseline", "kind": "grid", "grid": [{}]},
    "Linear regression": {"family": "Linear models", "kind": "reg", "make": lambda p: std(LinearRegression()), "grid": [{}]},
    "Ridge": {"family": "Linear models", "kind": "reg", "make": lambda p: std(Ridge(alpha=p["alpha"])),
              "grid": [{"alpha": float(a)} for a in np.logspace(-2, 4, 13)]},
    "Lasso": {"family": "Linear models", "kind": "reg", "make": lambda p: std(Lasso(alpha=p["alpha"], max_iter=50000)),
              "grid": [{"alpha": float(a)} for a in np.logspace(-4, 0.5, 10)]},
    "Logistic regression": {"family": "Logistic models", "kind": "clf",
                            "make": lambda p: std(LogisticRegression(C=p["C"], max_iter=5000)),
                            "grid": [{"C": float(c)} for c in np.logspace(-4, 2, 13)]},
    "Softmax ranking (model A)": {"family": "Logistic models", "kind": "softmax", "default": {"l2": 1.0},
                                  "grid": [{"l2": v} for v in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)]},
    "KNN": {"family": "Nearest neighbours", "kind": "reg",
            "make": lambda p: std(KNeighborsRegressor(n_neighbors=p["k"], p=p["p"])),
            "grid": [{"k": k, "p": pw} for pw in (2, 1) for k in (5, 10, 20, 50, 100, 200, 400)], "train_curve": True},
    "Decision tree": {"family": "Trees", "kind": "reg",
                      "make": lambda p: DecisionTreeRegressor(max_depth=p["depth"], min_samples_leaf=20, random_state=SEED),
                      "grid": [{"depth": dpt} for dpt in range(1, 13)], "train_curve": True},
    "Random forest": {"family": "Trees", "kind": "reg",
                      "make": lambda p: RandomForestRegressor(n_estimators=300, min_samples_leaf=p["leaf"], max_features=p["mf"],
                                                              n_jobs=2, random_state=SEED),
                      "grid": [{"leaf": lf, "mf": mf} for lf in (5, 20, 50) for mf in (0.33, 0.66)]},
    "Gradient boosting": {"family": "Trees", "kind": "reg",
                          "make": lambda p: HistGradientBoostingRegressor(learning_rate=p["lr"], max_depth=p["depth"], max_iter=p["n"],
                                                                         min_samples_leaf=20, random_state=SEED),
                          "grid": [{"lr": lr, "depth": dpt, "n": n} for lr in (0.03, 0.1) for dpt in (2, 3, 4) for n in (100, 300)]},
    "Kernel ridge (RBF)": {"family": "Kernel methods", "kind": "reg", "max_rows": KRR_MAX_ROWS,
                           "make": lambda p: std(KernelRidge(kernel="rbf", alpha=p["alpha"], gamma=p["gamma"])),
                           "grid": [{"alpha": a, "gamma": g} for a in (0.1, 1.0, 10.0) for g in (0.01, 0.03, 0.1)]},
    "Neural network (MLP)": {"family": "Neural networks", "kind": "reg",
                             "make": lambda p: std(MLPRegressor(hidden_layer_sizes=tuple(p["h"]), alpha=p["alpha"], early_stopping=True,
                                                                max_iter=2000, random_state=SEED)),
                             "grid": [{"h": h, "alpha": a} for h in ([16], [64, 32]) for a in (1e-4, 1e-2)]},
}


# --------------------------------------------------------------------------- data
def load():
    d = build().sort_values(["date", "raceId", "grid"]).reset_index(drop=True)
    d["y_pos"] = d.finish_pos.fillna(d.n_starters)
    return d


def tail_rows(train, n):
    return train if n is None or len(train) <= n else train.iloc[-n:]


# --------------------------------------------------------------------------- one fit
def fit_predict(name, params, train, test):
    """Returns a dict with 'score' (lower = predicted ahead) and optionally 'prob' (P(top 10)) and 'pos' for test rows."""
    s = SPECS[name]
    if s["kind"] == "grid":
        g = test.grid.to_numpy(float)
        return {"score": g, "pos": g}
    if s["kind"] == "softmax":
        prof = CarProfile().fit(train)
        m = OrderModel().fit(prof.transform(train), FEAT_A, l2=params["l2"])
        st = m.strength(prof.transform(test))
        return {"score": -st, "model": (prof, m)}
    tr = tail_rows(train, s.get("max_rows"))
    m = s["make"](params)
    if s["kind"] == "clf":
        m.fit(tr[X12], tr.top10)
        p = m.predict_proba(test[X12])[:, 1]
        return {"score": -p, "prob": p, "fitted": m}
    m.fit(tr[X12], tr.y_pos)
    pr = m.predict(test[X12])
    return {"score": pr, "pos": pr, "fitted": m}


def rank_in_race(score, grid):
    """Rank by score, ties broken by the grid (lower = ahead)."""
    order = np.lexsort((grid, score))
    r = np.empty(len(score), int)
    r[order] = np.arange(len(score))
    return r


def race_metrics(df, score):
    """Per race: pairs right / pairs, points scorers among the ten best scores."""
    rows = []
    for rid, idx in df.groupby("raceId", sort=False).indices.items():
        g = df.iloc[idx]
        sc, gr = score[idx], g.grid.to_numpy(float)
        r = rank_in_race(sc, gr)
        ahead = (sc[:, None] < sc[None, :]) | ((sc[:, None] == sc[None, :]) & (gr[:, None] < gr[None, :]))   # ties -> grid
        right = duel_right(g.finish_pos.to_numpy(float), ahead)
        scorers = int(g.top10.to_numpy()[r < 10].sum())
        rows.append((rid, int(right.sum()), int(len(right)), scorers))
    return pd.DataFrame(rows, columns=["raceId", "right", "pairs", "scorers"])


def pair_acc(df, score):
    m = race_metrics(df, score)
    return m.right.sum() / m.pairs.sum()


# --------------------------------------------------------------------------- cross-validation
def cross_validate(name, d, units):
    s = SPECS[name]
    cv = d[(d.year >= 2010) & (d.year <= 2019)].reset_index(drop=True)
    res = []
    for p in s["grid"]:
        right = pairs = tr_right = tr_pairs = 0
        mse = []
        for season in CV_SEASONS:
            key = f"cv|{json.dumps(p, sort_keys=True)}|{season}"
            u = units.get(key)
            if u is None:
                units.check()
                train, val = cv[cv.year != season].reset_index(drop=True), cv[cv.year == season].reset_index(drop=True)
                out = fit_predict(name, p, train, val)
                m = race_metrics(val, out["score"])
                u = {"right": int(m.right.sum()), "pairs": int(m.pairs.sum())}
                if "pos" in out:
                    u["mse"] = float(mean_squared_error(val.y_pos, out["pos"]))
                if s.get("train_curve") and "fitted" in out:
                    trs = tail_rows(train, s.get("max_rows")).reset_index(drop=True)
                    mt = race_metrics(trs, out["fitted"].predict(trs[X12]))
                    u["tr_right"], u["tr_pairs"] = int(mt.right.sum()), int(mt.pairs.sum())
                units.put(key, u)
            right, pairs = right + u["right"], pairs + u["pairs"]
            if "mse" in u:
                mse.append(u["mse"])
            if "tr_pairs" in u:
                tr_right, tr_pairs = tr_right + u["tr_right"], tr_pairs + u["tr_pairs"]
        rec = {"params": p, "cv_pair_acc": right / pairs}
        if mse:
            rec["cv_mse"] = float(np.mean(mse))
        if tr_pairs:
            rec["train_pair_acc"] = tr_right / tr_pairs
        res.append(rec)
        print(f"  {name} {p}: CV {rec['cv_pair_acc']:.4f}", flush=True)
    best = max(res, key=lambda r: r["cv_pair_acc"])
    default = s.get("default")
    if default is not None:          # flat CV curve: keep the default if it is within 0.05 points of the best
        dflt = next(r for r in res if r["params"] == default)
        if best["cv_pair_acc"] - dflt["cv_pair_acc"] < 0.0005:
            best = dflt
    return res, best["params"]


# --------------------------------------------------------------------------- tests
def softmax_race(prof, m, past, now, seed):
    """Model A on one race exactly as in f1duel.montecarlo: 10,000 simulations."""
    te = prof.transform(now).sort_values("grid").reset_index(drop=True)
    recent = past[past.year >= past.year.max() - 2]
    crash = float(((recent.finish_pos.isna()) & (recent.dnf_mechanical == 0)).mean())
    p_dnf = np.clip(te.team_mech_dnf.to_numpy() + crash, 0, 0.6)
    sim = simulate(m.strength(te), p_dnf, np.random.default_rng(seed))
    s = summarise_sims(sim)
    return te, sim, s


def evaluate_rows(name, test, out):
    """Per-driver predictions for the test rows (score, probability, position)."""
    keep = test[["raceId", "year", "round", "driverId", "grid", "finish_pos", "y_pos", "top10"]].copy()
    keep["model"] = name
    keep["score"] = out["score"]
    keep["prob"] = out.get("prob", np.nan)
    keep["pos"] = out.get("pos", np.nan)
    return keep


def test_model(name, params, d, units):
    per_race, preds = [], []
    for y in TEST_SEASONS:
        key = f"test|2020-2025|{y}"
        u = units.get(key)
        if u is None:
            units.check()
            r1, p1 = test_unit(name, params, d, season=y)
            u = {"per_race": r1, "preds": p1.to_dict("records")}
            units.put(key, u)
        per_race += u["per_race"]
        preds.append(pd.DataFrame(u["preds"]))
    for rnd in sorted(d[d.year == YEAR]["round"].unique()):
        key = f"test|2026|{rnd}"
        u = units.get(key)
        if u is None:
            units.check()
            r1, p1 = test_unit(name, params, d, rnd=int(rnd))
            u = {"per_race": r1, "preds": p1.to_dict("records")}
            units.put(key, u)
        per_race += u["per_race"]
        preds.append(pd.DataFrame(u["preds"]))
    return pd.DataFrame(per_race), pd.concat(preds, ignore_index=True)


def test_unit(name, params, d, season=None, rnd=None):
    """One season of test 1 (season-ahead) or one race of test 2 (2026, re-trained before the race)."""
    s = SPECS[name]
    per_race, preds = [], []
    for y in ([season] if season else []):
        train, test = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
        if s["kind"] == "softmax":
            prof = CarProfile().fit(train)
            m = OrderModel().fit(prof.transform(train), FEAT_A, l2=params["l2"])
            for rid in test.raceId.unique():
                now = test[test.raceId == rid]
                te, sim, sm = softmax_race(prof, m, train, now, seed=int(rid))
                right = duel_right(te.finish_pos.to_numpy(float), ahead_from_sims(sim))
                r = rank_in_race(sm.exp_pos.to_numpy(), te.grid.to_numpy(float))
                per_race.append({"test": "2020-2025", "year": y, "round": int(te["round"].iloc[0]), "raceId": int(rid),
                                 "right": int(right.sum()), "pairs": int(len(right)), "scorers": int(te.top10.to_numpy()[sm.p_top10.rank(ascending=False, method="first").to_numpy() <= 10].sum())})
                preds.append(evaluate_rows(name, te, {"score": sm.exp_pos.to_numpy(), "prob": sm.p_top10.to_numpy(), "pos": sm.exp_pos.to_numpy()}).assign(test="2020-2025"))
            continue
        out = fit_predict(name, params, train, test)
        m = race_metrics(test, out["score"]).assign(test="2020-2025", year=y)
        m["round"] = m.raceId.map(test.drop_duplicates("raceId").set_index("raceId")["round"])
        per_race += m.to_dict("records")
        preds.append(evaluate_rows(name, test, out).assign(test="2020-2025"))
    for rnd in ([rnd] if rnd else []):
        past = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < rnd))].reset_index(drop=True)
        now = d[(d.year == YEAR) & (d["round"] == rnd)].reset_index(drop=True)
        if s["kind"] == "softmax":
            prof = CarProfile().fit(past)
            m = OrderModel().fit(prof.transform(past), FEAT_A, l2=params["l2"])
            te, sim, sm = softmax_race(prof, m, past, now, seed=YEAR * 100 + int(rnd))
            right = duel_right(te.finish_pos.to_numpy(float), ahead_from_sims(sim))
            per_race.append({"test": "2026", "year": YEAR, "round": int(rnd), "raceId": int(now.raceId.iloc[0]),
                             "right": int(right.sum()), "pairs": int(len(right)),
                             "scorers": int(te.top10.to_numpy()[sm.p_top10.rank(ascending=False, method="first").to_numpy() <= 10].sum())})
            preds.append(evaluate_rows(name, te, {"score": sm.exp_pos.to_numpy(), "prob": sm.p_top10.to_numpy(), "pos": sm.exp_pos.to_numpy()}).assign(test="2026"))
            continue
        out = fit_predict(name, params, past, now)
        m = race_metrics(now, out["score"]).assign(test="2026", year=YEAR, round=int(rnd))
        per_race += m.to_dict("records")
        preds.append(evaluate_rows(name, now, out).assign(test="2026"))
    for r in per_race:
        for k, v in list(r.items()):
            if isinstance(v, (np.integer,)):
                r[k] = int(v)
    return per_race, pd.concat(preds, ignore_index=True)


def run_group(names, d, seconds=None):
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for name in names:
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        f = OUT / f"model_{slug}.json"
        if f.exists():
            print("cached:", name)
            continue
        t0 = time.time()
        print("==", name, flush=True)
        units = Units(slug, None if seconds is None else max(1.0, seconds - (time.time() - t_start)))
        try:
            cv, best = cross_validate(name, d, units)
            per_race, preds = test_model(name, best, d, units)
        except Budget:
            print(f"PAUSED in {name}: run the same command again to continue", flush=True)
            return
        preds.to_csv(OUT / f"pred_{slug}.csv", index=False)
        json.dump({"name": name, "family": SPECS[name]["family"], "cv": cv, "best": best,
                   "per_race": per_race.to_dict("records"), "seconds": round(time.time() - t0, 1)},
                  open(f, "w"), indent=1, default=float)
        print(f"   done {name} in {time.time() - t0:.0f}s, best {best}", flush=True)


# --------------------------------------------------------------------------- extras: PCA, k-means, Lasso path, boosting curve
def extras(d, seconds=None):
    OUT.mkdir(parents=True, exist_ok=True)
    E = {}
    hist = d[d.year <= 2025]
    teams = hist.drop_duplicates(["raceId", "team"])
    Z = StandardScaler().fit_transform(teams[TEAM_STATS])
    pca = PCA().fit(Z)
    E["pca"] = {"features": TEAM_STATS, "explained": pca.explained_variance_ratio_.tolist(),
                "loadings_pc1": pca.components_[0].tolist(), "loadings_pc2": pca.components_[1].tolist(), "n": int(len(teams))}
    prof = CarProfile().fit(hist)
    zc = prof._z(teams)
    km = []
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(zc), size=min(3000, len(zc)), replace=False)
    for k in range(2, 9):
        m = KMeans(k, n_init=20, random_state=SEED).fit(zc)
        km.append({"k": k, "inertia": float(m.inertia_), "silhouette": float(silhouette_score(zc[sample], m.labels_[sample]))})
    E["kmeans"] = km
    cv = d[(d.year >= 2010) & (d.year <= 2019)]
    Xs = StandardScaler().fit_transform(cv[X12])
    alphas, coefs, _ = lasso_path(Xs, cv.y_pos.to_numpy() - cv.y_pos.mean(), alphas=np.logspace(-3, 0.7, 40))
    E["lasso_path"] = {"alphas": alphas.tolist(), "coefs": coefs.tolist(), "features": X12}
    # boosting: training vs validation pair accuracy as trees are added (learning rate 0.1, depth 3)
    part = OUT / "partial_extras.json"
    done = json.load(open(part)) if part.exists() else {}
    t0 = time.time()
    curve = []
    for n in (5, 10, 25, 50, 100, 200, 400, 800):
        if str(n) in done:
            curve.append(done[str(n)])
            continue
        if seconds and time.time() - t0 > seconds:
            print("PAUSED extras: run again", flush=True)
            return
        right = pairs = tr_right = tr_pairs = 0
        for season in CV_SEASONS:
            train, val = cv[cv.year != season].reset_index(drop=True), cv[cv.year == season].reset_index(drop=True)
            m = HistGradientBoostingRegressor(learning_rate=0.1, max_depth=3, max_iter=n, min_samples_leaf=20,
                                              early_stopping=False, random_state=SEED).fit(train[X12], train.y_pos)
            a = race_metrics(val, m.predict(val[X12]))
            b = race_metrics(train, m.predict(train[X12]))
            right, pairs, tr_right, tr_pairs = right + a.right.sum(), pairs + a.pairs.sum(), tr_right + b.right.sum(), tr_pairs + b.pairs.sum()
        curve.append({"n": n, "cv": right / pairs, "train": tr_right / tr_pairs})
        done[str(n)] = curve[-1]
        json.dump(done, open(part, "w"), default=float)
        print("boosting", n, round(right / pairs, 4), round(tr_right / tr_pairs, 4), flush=True)
    E["boosting_curve"] = curve
    json.dump(E, open(OUT / "extras.json", "w"), indent=1, default=float)


# --------------------------------------------------------------------------- summary
def summary():
    rows, allp = [], []
    for f in sorted(OUT.glob("model_*.json")):
        M = json.load(open(f))
        pr = pd.DataFrame(M["per_race"])
        slug = f.stem[len("model_"):]
        P = pd.read_csv(OUT / f"pred_{slug}.csv")
        allp.append(P)
        best_cv = max(c["cv_pair_acc"] for c in M["cv"])
        rec = {"model": M["name"], "family": M["family"], "best": M["best"], "cv_pair_acc": best_cv}
        for t in ("2020-2025", "2026"):
            q, p = pr[pr.test == t], P[P.test == t]
            rec[t] = {"races": int(len(q)), "pair_acc": float(q.right.sum() / q.pairs.sum()), "scorers": float(q.scorers.mean()),
                      "auc_top10": float(roc_auc_score(p.top10, -p.score))}
            if p.pos.notna().all():
                rec[t].update({"rmse": float(np.sqrt(mean_squared_error(p.y_pos, p.pos))), "mae": float(mean_absolute_error(p.y_pos, p.pos)),
                               "r2": float(r2_score(p.y_pos, p.pos))})
        rows.append(rec)
    base = {r["model"]: r for r in rows}.get("Grid rule")
    for r in rows:
        for t in ("2020-2025", "2026"):
            q = pd.DataFrame(json.load(open(OUT / f"model_{r['model'].lower().replace(' ', '_').replace('(', '').replace(')', '')}.json"))["per_race"])
            g = pd.DataFrame(json.load(open(OUT / "model_grid_rule.json"))["per_race"])
            q, g = q[q.test == t].set_index("raceId"), g[g.test == t].set_index("raceId")
            acc_m, acc_g = q.right / q.pairs, g.right / g.pairs
            r[t]["races_beating_grid"] = int((acc_m > acc_g.reindex(acc_m.index)).sum())
    json.dump(sorted(rows, key=lambda r: -r["2020-2025"]["pair_acc"]), open(OUT / "summary.json", "w"), indent=1, default=float)
    for r in sorted(rows, key=lambda r: -r["2020-2025"]["pair_acc"]):
        print(f"{r['model']:<28} CV {r['cv_pair_acc']:.4f}  20-25 {r['2020-2025']['pair_acc']:.4f}  26 {r['2026']['pair_acc']:.4f}  "
              f"AUC {r['2020-2025']['auc_top10']:.3f}  scorers {r['2020-2025']['scorers']:.2f}  beat grid {r['2020-2025']['races_beating_grid']}/{r['2020-2025']['races']}  {r['best']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "run":
        run_group([n.strip() for n in sys.argv[2].split(",")], load(), float(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == "extras":
        extras(load(), float(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        summary()
