"""Every learned number the final report quotes, written to results/ml/parameters.json.

  1. Model A (softmax ranking): weights theta, the standardisation used (means and SDs in the original units),
     the k-means car families (centroids in original units), the crash rate used in the simulation;
     fitted (a) on all races before the 2026 season and (b) on all races before Sao Paulo 2026.
  2. Worked example: Sao Paulo 2026, driver by driver, from the features to the score and the simulation.
  3. The benchmark models fitted with the settings chosen by cross-validation on all races before 2026:
     coefficients of the linear models and of logistic regression, and how many numbers each model learns.
Usage: python -m f1duel.report_params
"""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from .ml_benchmark import OUT, SEED, SPECS, X12, load, tail_rows
from .model import CarProfile
from .montecarlo import FEAT_A, OrderModel, simulate, summarise_sims

FAMILY = {0: "top", 1: "midfield", 2: "unreliable"}


def model_a(past):
    prof = CarProfile().fit(past)
    A = OrderModel().fit(prof.transform(past), FEAT_A, l2=1.0)
    m, s = A.scaler.mean_, A.scaler.scale_
    mu, sd = prof.scaler.mean_, prof.scaler.scale_          # team points, mechanical-failure rate (team-race rows)
    units = {"grid": (m[0], s[0]), "quali_gap": (m[1], s[1]), "practice_gap": (m[2], s[2]),
             "team_points": (mu[0] + m[3] * sd[0], sd[0] * s[3]), "tier_top": (m[4], s[4]), "tier_unrel": (m[5], s[5])}
    cents = []
    for c, z in enumerate(prof.kmeans.cluster_centers_):
        teams = past.drop_duplicates(["raceId", "team"])
        lab = prof.kmeans.predict(prof._z(teams))
        rows = past.assign(t=prof.kmeans.predict(prof._z(past)))
        cents.append({"family": FAMILY[prof.rank[c]], "team_points": float(mu[0] + z[0] * sd[0]),
                      "mech_failure_rate": float(mu[1] - z[1] * sd[1]), "team_races": int((lab == c).sum()),
                      "top10_rate": float(rows[rows.t == c].top10.mean())})
    recent = past[past.year >= past.year.max() - 2]
    crash = float(((recent.finish_pos.isna()) & (recent.dnf_mechanical == 0)).mean())
    return prof, A, {"races": int(past.raceId.nunique()), "starts": int(len(past)), "l2": 1.0,
                     "theta": dict(zip(FEAT_A, A.w.round(4).tolist())),
                     "mean_sd_original_units": {k: [float(a), float(b)] for k, (a, b) in units.items()},
                     "families": sorted(cents, key=lambda r: ["top", "midfield", "unreliable"].index(r["family"])),
                     "crash_rate": crash}


def run():
    d = load()
    out = {}
    pre26 = d[d.year < 2026]
    _, _, out["model_A_before_2026"] = model_a(pre26)
    # ---------------------------------------------------------------- worked example: Sao Paulo 2026 (round 20)
    rnd = 20
    past = d[(d.year < 2026) | ((d.year == 2026) & (d["round"] < rnd))]
    now = d[(d.year == 2026) & (d["round"] == rnd)]
    prof, A, info = model_a(past)
    out["model_A_before_sao_paulo"] = info
    te = prof.transform(now).sort_values("grid").reset_index(drop=True)
    z = A.scaler.transform(te[FEAT_A])
    s = A.strength(te)
    p_dnf = np.clip(te.team_mech_dnf.to_numpy() + info["crash_rate"], 0, 0.6)
    pos, dnf = simulate(s, p_dnf, np.random.default_rng(2026 * 100 + rnd))
    sm = summarise_sims((pos, dnf))
    drivers = []
    for i, r in te.iterrows():
        drivers.append({"driver": r.driver_name, "team": r.team_name, "grid": int(r.grid), "quali_gap": float(r.quali_gap),
                        "practice_gap": float(r.practice_gap), "team_points": float(r.team_points),
                        "family": FAMILY[int(r.tier)], "z": dict(zip(FEAT_A, z[i].round(3).tolist())),
                        "contrib": dict(zip(FEAT_A, (z[i] * A.w).round(3).tolist())), "score": float(s[i]),
                        "p_retire": float(p_dnf[i]), "p_win": float(sm.p_win[i]), "p_top10": float(sm.p_top10[i]),
                        "exp_pos": float(sm.exp_pos[i]),
                        "finish": None if np.isnan(r.finish_pos) else int(r.finish_pos)})
    name = {r["driver"].split()[-1]: k for k, r in enumerate(drivers)}
    pairs = {}
    for a, b in (("Verstappen", "Norris"), ("Verstappen", "Hamilton"), ("Leclerc", "Bearman"), ("Hamilton", "Hülkenberg")):
        i, j = name[a], name[b]
        pairs[f"{a}>{b}"] = {"sigmoid": float(1 / (1 + np.exp(-(s[i] - s[j])))), "simulated": float((pos[:, i] < pos[:, j]).mean())}
    out["sao_paulo_2026"] = {"drivers": drivers, "pairs": pairs}
    # ---------------------------------------------------------------- benchmark models, chosen settings, all races before 2026
    best = {n: json.load(open(OUT / f"model_{n.lower().replace(' ', '_').replace('(', '').replace(')', '')}.json"))["best"]
            for n in SPECS if n != "Grid rule"}
    fitted = {}
    for n in ("Linear regression", "Ridge", "Lasso"):
        m = SPECS[n]["make"](best[n]).fit(pre26[X12], pre26.y_pos)
        lin = m[-1]
        fitted[n] = {"intercept": float(lin.intercept_), "coef": dict(zip(X12, lin.coef_.round(4).tolist())),
                     "nonzero": int((np.abs(lin.coef_) > 1e-9).sum()), "learned": len(X12) + 1}
    m = SPECS["Logistic regression"]["make"](best["Logistic regression"]).fit(pre26[X12], pre26.top10)
    fitted["Logistic regression"] = {"intercept": float(m[-1].intercept_[0]), "coef": dict(zip(X12, m[-1].coef_[0].round(4).tolist())),
                                     "learned": len(X12) + 1}
    t3 = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=SEED).fit(pre26[X12], pre26.y_pos)
    t4 = SPECS["Decision tree"]["make"](best["Decision tree"]).fit(pre26[X12], pre26.y_pos)
    def top_levels(t, depth):
        tr, keep = t.tree_, []
        def walk(n, k):
            if k >= depth or tr.children_left[n] == -1:
                return
            keep.append((k, X12[tr.feature[n]], round(float(tr.threshold[n]), 3)))
            walk(tr.children_left[n], k + 1); walk(tr.children_right[n], k + 1)
        walk(0, 0)
        return keep
    fitted["Decision tree"] = {"leaves": int(t4.get_n_leaves()), "learned": int(t4.tree_.node_count),
                               "first_three_levels_equal_depth3": top_levels(t3, 3) == top_levels(t4, 3)}
    p = best["Random forest"]
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=p["leaf"], max_features=p["mf"], n_jobs=2,
                               random_state=SEED).fit(pre26[X12], pre26.y_pos)
    fitted["Random forest"] = {"trees": 300, "leaves": int(sum(e.get_n_leaves() for e in rf.estimators_)),
                               "learned": int(sum(e.tree_.node_count for e in rf.estimators_))}
    p = best["Gradient boosting"]
    gb = HistGradientBoostingRegressor(learning_rate=p["lr"], max_depth=p["depth"], max_iter=p["n"], min_samples_leaf=20,
                                       random_state=SEED).fit(pre26[X12], pre26.y_pos)
    nodes = sum(len(pr[0].nodes) for pr in gb._predictors)
    fitted["Gradient boosting"] = {"trees": int(gb.n_iter_), "learned": int(nodes)}
    krr = SPECS["Kernel ridge (RBF)"]["make"](best["Kernel ridge (RBF)"]).fit(tail_rows(pre26, 4000)[X12], tail_rows(pre26, 4000).y_pos)
    fitted["Kernel ridge (RBF)"] = {"learned": int(np.size(krr[-1].dual_coef_)), "training_starts": 4000}
    mlp = SPECS["Neural network (MLP)"]["make"](best["Neural network (MLP)"]).fit(pre26[X12], pre26.y_pos)
    fitted["Neural network (MLP)"] = {"learned": int(sum(w.size for w in mlp[-1].coefs_) + sum(b.size for b in mlp[-1].intercepts_)),
                                      "layers": [len(X12)] + list(best["Neural network (MLP)"]["h"]) + [1], "epochs": int(mlp[-1].n_iter_)}
    fitted["KNN"] = {"learned": 0, "stored_starts": int(len(pre26)), "k": best["KNN"]["k"]}
    fitted["Softmax ranking (model A)"] = {"learned": len(FEAT_A)}
    out["benchmark_fitted_before_2026"] = {"best": best, "fitted": fitted, "starts": int(len(pre26))}
    json.dump(out, open(OUT / "parameters.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "sao_paulo_2026"}, indent=1, ensure_ascii=False, default=float)[:6000])


def extra():
    """(a) the boosting validation curve for the settings actually used (learning rate 0.03, depth 4);
    (b) the k-means families of the model used for Sao Paulo 2026, one row per team and race (figure 3d)."""
    from .ml_benchmark import CV_SEASONS, race_metrics
    d = load()
    P = json.load(open(OUT / "parameters.json"))
    cv = d[(d.year >= 2010) & (d.year <= 2019)]
    curve = []
    for n in (10, 25, 50, 100, 200, 400, 800):
        right = pairs = tr_right = tr_pairs = 0
        for season in CV_SEASONS:
            train, val = cv[cv.year != season].reset_index(drop=True), cv[cv.year == season].reset_index(drop=True)
            m = HistGradientBoostingRegressor(learning_rate=0.03, max_depth=4, max_iter=n, min_samples_leaf=20,
                                              early_stopping=False, random_state=SEED).fit(train[X12], train.y_pos)
            a, b = race_metrics(val, m.predict(val[X12])), race_metrics(train, m.predict(train[X12]))
            right, pairs, tr_right, tr_pairs = right + a.right.sum(), pairs + a.pairs.sum(), tr_right + b.right.sum(), tr_pairs + b.pairs.sum()
        curve.append({"n": n, "cv": right / pairs, "train": tr_right / tr_pairs})
        print("boosting used settings", n, round(right / pairs, 4), round(tr_right / tr_pairs, 4), flush=True)
    P["boosting_curve_used"] = curve
    past = d[(d.year < 2026) | ((d.year == 2026) & (d["round"] < 20))]
    prof = CarProfile().fit(past)
    teams = past.drop_duplicates(["raceId", "team"]).copy()
    teams["family"] = [FAMILY[prof.rank[c]] for c in prof.kmeans.predict(prof._z(teams))]
    teams[["year", "team", "team_points", "team_mech_dnf", "family"]].to_csv(OUT / "kmeans_before_sao_paulo.csv", index=False)
    json.dump(P, open(OUT / "parameters.json", "w"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    import sys
    extra() if len(sys.argv) > 1 and sys.argv[1] == "extra" else run()
