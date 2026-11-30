"""Model A's forecast order, and every number that depends on it.

One rule. Model A simulates a race 10,000 times (f1duel.montecarlo.simulate). Driver i is forecast ahead of
driver j if i finishes ahead of j in more than half of the simulations (f1duel.montecarlo.ahead_from_sims).
A driver's forecast position is 1 + the number of drivers forecast ahead of him (ties, if any, by the grid).

The pair accuracies of the report already use this rule (f1duel.ml_benchmark, f1duel.montecarlo, f1duel.choose).
This module applies the same rule, with the same models and the same random seeds, to the numbers that were
first computed in another way:
  points scorers found  the ten first of the forecast order      (before: the ten highest chances of a top ten)
  AUC                   the forecast position as the score       (before: the average simulated position)
  favourite             the first of the forecast order          (before: the highest chance to win)
  cross-validation      the simulated order on the season set aside   (before: the order of the scores)
  feature importance    pairs lost when one input is shuffled, simulated order   (before: order of the scores)
For comparison only, it also scores two other orders: by the score alone and by the average simulated position.

Usage: python -m f1duel.one_order [tests] [cv] [importance] [breakdown]   ->   results/ml/one_order.json
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from .ml_benchmark import CV_SEASONS, OUT, SEED, SPECS, TEST_SEASONS, YEAR, load, rank_in_race, softmax_race
from .model import CarProfile
from .montecarlo import FEAT_A, OrderModel, ahead_from_sims, duel_right, simulate

PATH = OUT / "one_order.json"
A = "Softmax ranking (model A)"
GROUPS_A = {"grid": ["grid"], "quali_gap": ["quali_gap"], "practice_gap": ["practice_gap"], "team_points": ["car_perf"],
            "car_family": ["tier_top", "tier_unrel"]}
REPEATS = 10


def save(key, value):
    out = json.load(open(PATH)) if PATH.exists() else {}
    out[key] = value
    json.dump(out, open(PATH, "w"), indent=1, default=float)


def position(ahead, grid):
    """Forecast position of each driver (1 = first): 1 + number of drivers forecast ahead of him; ties by the grid."""
    return rank_in_race(ahead.sum(axis=0).astype(float), grid) + 1


def order_right(real, score, grid):
    """Pairs called right by the order of `score` (lower = ahead; ties by the grid)."""
    ahead = (score[:, None] < score[None, :]) | ((score[:, None] == score[None, :]) & (grid[:, None] < grid[None, :]))
    return int(duel_right(real, ahead).sum())


def one_race(prof, m, past, now, seed):
    te, sim, sm = softmax_race(prof, m, past, now, seed)
    grid, real = te.grid.to_numpy(float), te.finish_pos.to_numpy(float)
    top10 = te.top10.to_numpy().astype(bool)
    ahead = ahead_from_sims(sim)
    pos = position(ahead, grid)
    right = duel_right(real, ahead)
    old_pick = sm.p_top10.rank(ascending=False, method="first").to_numpy() <= 10
    rec = {"raceId": int(te.raceId.iloc[0]), "year": int(te.year.iloc[0]), "round": int(te["round"].iloc[0]),
           "pairs": int(len(right)), "right": int(right.sum()),
           "complete_order": bool(sorted(ahead.sum(axis=0).tolist()) == list(range(len(pos)))),
           "right_position_order": order_right(real, pos.astype(float), grid),
           "scorers": int(top10[pos <= 10].sum()), "scorers_old_rule": int(top10[old_pick].sum()),
           "favourite": te.driver_name[int(np.argmin(pos))], "favourite_won": bool(real[int(np.argmin(pos))] == 1),
           "favourite_old_rule_won": bool(real[int(sm.p_win.idxmax())] == 1),
           "right_score_order": order_right(real, -m.strength(te), grid),
           "right_mean_position_order": order_right(real, sm.exp_pos.to_numpy(), grid)}
    rows = [{"raceId": rec["raceId"], "driver": te.driver_name[i], "grid": int(grid[i]), "top10": bool(top10[i]),
             "finish": None if np.isnan(real[i]) else int(real[i]), "position": int(pos[i]),
             "score": float(m.strength(te)[i]), "mean_position": float(sm.exp_pos[i]), "p_top10": float(sm.p_top10[i]),
             "p_win": float(sm.p_win[i])} for i in range(len(pos))]
    return rec, rows


def total(recs, key="right"):
    return sum(r[key] for r in recs) / sum(r["pairs"] for r in recs)


def block(recs, rows):
    y = np.array([r["top10"] for r in rows])
    return {"races": len(recs), "pair_acc": total(recs), "pair_acc_position_order": total(recs, "right_position_order"),
            "complete_orders": int(sum(r["complete_order"] for r in recs)),
            "scorers": float(np.mean([r["scorers"] for r in recs])),
            "scorers_old_rule": float(np.mean([r["scorers_old_rule"] for r in recs])),
            "auc_top10": float(roc_auc_score(y, -np.array([r["position"] for r in rows], float))),
            "auc_top10_old_rule": float(roc_auc_score(y, -np.array([r["mean_position"] for r in rows]))),
            "favourite_won": int(sum(r["favourite_won"] for r in recs)),
            "favourite_old_rule_won": int(sum(r["favourite_old_rule_won"] for r in recs)),
            "pair_acc_score_order": total(recs, "right_score_order"),
            "pair_acc_mean_position_order": total(recs, "right_mean_position_order"), "per_race": recs}


def tests(d):
    recs, rows = [], []
    for y in TEST_SEASONS:
        train, test = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
        prof = CarProfile().fit(train)
        m = OrderModel().fit(prof.transform(train), FEAT_A, l2=1.0)
        for rid in test.raceId.unique():
            r, w = one_race(prof, m, train, test[test.raceId == rid], seed=int(rid))
            recs.append(r), rows.extend(w)
        print(y, flush=True)
    save("2020-2025", block(recs, rows))
    recs, rows, last = [], [], None
    for rnd in sorted(d[d.year == YEAR]["round"].unique()):
        past = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < rnd))].reset_index(drop=True)
        now = d[(d.year == YEAR) & (d["round"] == rnd)].reset_index(drop=True)
        prof = CarProfile().fit(past)
        m = OrderModel().fit(prof.transform(past), FEAT_A, l2=1.0)
        r, w = one_race(prof, m, past, now, seed=YEAR * 100 + int(rnd))
        recs.append(r), rows.extend(w)
        last = w
    save("2026", block(recs, rows))
    save("last_race_2026", sorted(last, key=lambda r: r["position"]))
    for t in ("2020-2025", "2026"):
        b = json.load(open(PATH))[t]
        print(t, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in b.items() if k != "per_race"})


def cv(d):
    """Leave-one-season-out on 2014-2019, as in f1duel.ml_benchmark, with the simulated order."""
    c = d[(d.year >= 2010) & (d.year <= 2019)].reset_index(drop=True)
    out = []
    for p in SPECS[A]["grid"]:
        right = pairs = right_s = 0
        for season in CV_SEASONS:
            train, val = c[c.year != season].reset_index(drop=True), c[c.year == season].reset_index(drop=True)
            prof = CarProfile().fit(train)
            m = OrderModel().fit(prof.transform(train), FEAT_A, l2=p["l2"])
            for rid in val.raceId.unique():
                te, sim, _ = softmax_race(prof, m, train, val[val.raceId == rid], seed=int(rid))
                grid, real = te.grid.to_numpy(float), te.finish_pos.to_numpy(float)
                r = duel_right(real, ahead_from_sims(sim))
                right, pairs = right + int(r.sum()), pairs + int(len(r))
                right_s += order_right(real, -m.strength(te), grid)
        out.append({"params": p, "cv_pair_acc": right / pairs, "cv_pair_acc_score_order": right_s / pairs, "pairs": pairs})
        print(p, round(right / pairs, 4), round(right_s / pairs, 4), flush=True)
    save("cv", out)


def importance(d, seasons=None):
    """Each input of model A is shuffled among the drivers of each race of 2020-2025 (10 repeats); its importance
    is the loss of pair accuracy of the simulated order. The same random draws are used with and without the shuffle."""
    done = (json.load(open(PATH)) if PATH.exists() else {}).get("importance_parts", {})
    for y in (seasons or TEST_SEASONS):
        if str(y) in done:
            continue
        rng = np.random.default_rng(SEED + y)
        train, test = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
        prof = CarProfile().fit(train)
        m = OrderModel().fit(prof.transform(train), FEAT_A, l2=1.0)
        recent = train[train.year >= train.year.max() - 2]
        crash = float(((recent.finish_pos.isna()) & (recent.dnf_mechanical == 0)).mean())
        part = {"pairs": 0, "base": 0, **{f: 0 for f in GROUPS_A}}
        for rid in test.raceId.unique():
            te = prof.transform(test[test.raceId == rid]).sort_values("grid").reset_index(drop=True)
            real = te.finish_pos.to_numpy(float)
            p_dnf = np.clip(te.team_mech_dnf.to_numpy() + crash, 0, 0.6)

            def right(x):
                pos = simulate(m.strength(x), p_dnf, np.random.default_rng(int(rid)))[0]
                ahead = (pos[:, :, None] < pos[:, None, :]).mean(axis=0) > 0.5
                return int(duel_right(real, ahead).sum())

            base = right(te)
            part["pairs"] += int(len(duel_right(real, np.zeros((len(te), len(te)), bool))))
            part["base"] += base
            for f, cols in GROUPS_A.items():
                for _ in range(REPEATS):
                    x = te.copy()
                    x[cols] = x[cols].to_numpy()[rng.permutation(len(te))]
                    part[f] += right(x)
        done[str(y)] = part
        save("importance_parts", done)
        print(y, part, flush=True)
    if all(str(y) in done for y in TEST_SEASONS):
        pairs = sum(p["pairs"] for p in done.values())
        base = sum(p["base"] for p in done.values()) / pairs
        save("modelA_permutation_pts", {f: 100 * (base - sum(p[f] for p in done.values()) / (REPEATS * pairs)) for f in GROUPS_A})
        save("modelA_permutation_base", base)
        print(json.load(open(PATH))["modelA_permutation_pts"], base)


def breakdown(d):
    """Where the pairs are: for each test, the pairs called right by model A (one order) and by the grid among
    (a) pairs of two points scorers, (b) pairs with exactly one retired driver, (c) pairs of two finishers."""
    out = {}
    for name in ("2020-2025", "2026"):
        tot = {k: {"pairs": 0, "A": 0, "grid": 0} for k in ("all", "two_scorers", "one_retired", "two_finishers")}

        def add(te, ahead):
            grid, real = te.grid.to_numpy(float), te.finish_pos.to_numpy(float)
            fin = np.nan_to_num(real, nan=99.0)
            i, j = np.triu_indices(len(fin), 1)
            keep = ~((fin[i] == 99) & (fin[j] == 99))
            i, j = i[keep], j[keep]
            truth = fin[i] < fin[j]
            ra, rg = ahead[i, j] == truth, (grid[i] < grid[j]) == truth
            masks = {"all": np.ones(len(i), bool), "two_scorers": (fin[i] <= 10) & (fin[j] <= 10),
                     "one_retired": (fin[i] == 99) ^ (fin[j] == 99), "two_finishers": (fin[i] < 99) & (fin[j] < 99)}
            for k, m in masks.items():
                tot[k]["pairs"] += int(m.sum()); tot[k]["A"] += int(ra[m].sum()); tot[k]["grid"] += int(rg[m].sum())

        if name == "2020-2025":
            for y in TEST_SEASONS:
                train, test = d[d.year < y].reset_index(drop=True), d[d.year == y].reset_index(drop=True)
                prof = CarProfile().fit(train)
                m = OrderModel().fit(prof.transform(train), FEAT_A, l2=1.0)
                for rid in test.raceId.unique():
                    te, sim, _ = softmax_race(prof, m, train, test[test.raceId == rid], seed=int(rid))
                    add(te, ahead_from_sims(sim))
        else:
            for rnd in sorted(d[d.year == YEAR]["round"].unique()):
                past = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < rnd))].reset_index(drop=True)
                now = d[(d.year == YEAR) & (d["round"] == rnd)].reset_index(drop=True)
                prof = CarProfile().fit(past)
                m = OrderModel().fit(prof.transform(past), FEAT_A, l2=1.0)
                te, sim, _ = softmax_race(prof, m, past, now, seed=YEAR * 100 + int(rnd))
                add(te, ahead_from_sims(sim))
        out[name] = tot
        print(name, {k: (v["pairs"], round(100 * v["A"] / v["pairs"], 1), round(100 * v["grid"] / v["pairs"], 1)) for k, v in tot.items()}, flush=True)
    save("breakdown", out)


if __name__ == "__main__":
    args = sys.argv[1:] or ["tests", "cv", "importance", "breakdown"]
    data = load()
    if "breakdown" in args:
        breakdown(data)
    if "tests" in args:
        tests(data)
    if "cv" in args:
        cv(data)
    if "importance" in args:
        importance(data, [int(a) for a in args if a.isdigit()] or None)
