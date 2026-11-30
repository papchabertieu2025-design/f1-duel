"""Part VIII - Model A vs Model B on every 2026 Grand Prix, with Monte Carlo simulation.

  Model A  (full model)  : the race is decided by grid, qualifying gap, practice gap and the car
                           (team points + k-means family). Same 6 predictors as the rest of the project.
  Model B  (grid rule)   : finishing order = starting grid. Nothing else.
  Model B-sim            : model B made random: it knows ONLY the grid slot (fitted on past races),
                           so it can be simulated exactly like model A. A and B-sim differ in one thing:
                           the extra information of model A.

How one race is simulated (10,000 times per Grand Prix):
  1. every driver gets a strength s = theta . x  (theta fitted on past finishing orders, see OrderModel)
  2. retirements: each driver retires with probability = his team's mechanical-failure rate (last 10 races)
     + the average rate of crashes/other retirements (last 3 seasons); retired drivers go to the back
  3. the other drivers are ordered by a softmax draw: the winner is drawn with P = exp(s_i)/sum exp(s_j),
     removed, then P2 is drawn among the rest, and so on (Plackett-Luce = the course's softmax, repeated).
     Fast version used here: sort s_i + Gumbel noise (mathematically the same draw).

Everything a race is predicted with is known BEFORE that race starts (models re-trained before each round).

Usage: python -m f1duel.montecarlo
  -> results/montecarlo/2026_rXX_<circuit>.csv (one table per race: model A, B, B-sim and reality)
  -> results/montecarlo/summary.csv + summary.json   (one row per race + verdict)
  -> reports/montecarlo_2026.md                      (readable, race by race)
  -> figures/08_model_A_vs_B.png
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

from .data import ROOT, RAW, build
from .model import AFTER_QUALI, CarProfile
from .tracks import HARD_TO_OVERTAKE

YEAR = 2026
N_SIMS = 10_000
FEAT_A = AFTER_QUALI                 # grid, quali_gap, practice_gap, car_perf, tier_top, tier_unrel
FEAT_B = ["grid"]
OUT = ROOT / "results" / "montecarlo"


# --------------------------------------------------------------------------- the model of a whole race
class OrderModel:
    """Plackett-Luce ('exploded softmax'): P(order) = prod_k exp(s_(k)) / sum_{j still racing} exp(s_j).
    The softmax of the winner model, applied again for P2, P3, ... Fitted on the finishing order of every
    classified driver in past races (maximum likelihood, L2 penalty, gradient written by hand)."""

    def fit(self, train, features, l2=1.0):
        self.features = features
        self.scaler = StandardScaler().fit(train[features])
        fin = train[train.finish_pos.notna()].sort_values(["raceId", "finish_pos"])
        groups = [self.scaler.transform(g[features]) for _, g in fin.groupby("raceId") if len(g) > 1]
        n = max(len(g) for g in groups)
        X = np.zeros((len(groups), n, len(features)))
        M = np.zeros((len(groups), n))
        for r, g in enumerate(groups):
            X[r, :len(g)], M[r, :len(g)] = g, 1

        def loss_and_grad(w):
            s = X @ w
            s = s - np.where(M > 0, s, -np.inf).max(axis=1, keepdims=True)
            e = np.exp(s) * M
            D = np.cumsum(e[:, ::-1], axis=1)[:, ::-1]                          # sum over drivers still racing
            EX = np.cumsum((e[..., None] * X)[:, ::-1], axis=1)[:, ::-1]
            valid = (M > 0) & (D > 0)
            logD = np.log(np.where(valid, D, 1.0))
            loss = -np.sum((s - logD) * valid) + l2 * w @ w / 2
            grad = np.sum(((EX / np.where(valid, D, 1.0)[..., None]) - X) * valid[..., None], axis=(0, 1)) + l2 * w
            return loss, grad

        self.w = minimize(loss_and_grad, np.zeros(len(features)), jac=True, method="L-BFGS-B").x
        return self

    def strength(self, df):
        return self.scaler.transform(df[self.features]) @ self.w


def simulate(strength, p_dnf, rng, n=N_SIMS):
    """Finishing positions (n simulations x drivers). Retired drivers are placed behind every finisher."""
    m = len(strength)
    noisy = strength[None, :] + rng.gumbel(size=(n, m))
    dnf = rng.random((n, m)) < p_dnf[None, :]
    noisy = np.where(dnf, noisy - 1e6, noisy)                                       # retirement -> back
    order = np.argsort(-noisy, axis=1)
    pos = np.empty_like(order)
    pos[np.arange(n)[:, None], order] = np.arange(1, m + 1)[None, :]
    return pos, dnf


def summarise_sims(sim):
    """Per driver. The 80% range is the finishing position when the driver reaches the flag (10th-90th percentile);
    the chance of retiring is given separately (p_dnf)."""
    pos, dnf = sim
    fin = np.where(dnf, np.nan, pos.astype(float))
    return pd.DataFrame({"p_win": (pos == 1).mean(0), "p_podium": (pos <= 3).mean(0), "p_top10": (pos <= 10).mean(0),
                         "p_dnf": dnf.mean(0), "exp_pos": pos.mean(0),
                         "lo80": np.nanpercentile(fin, 10, axis=0).round().astype(int),
                         "hi80": np.nanpercentile(fin, 90, axis=0).round().astype(int)})


# --------------------------------------------------------------------------- scoring one race
def duel_right(real, pred_ahead):
    """For every pair (i, j) of the race: was it called right? real: finish (NaN = retired);
    pred_ahead[i, j] True if i predicted ahead of j. Pairs where both drivers retired are dropped."""
    fin = np.nan_to_num(real, nan=99.0)
    i, j = np.triu_indices(len(fin), 1)
    keep = ~((fin[i] == 99) & (fin[j] == 99))
    i, j = i[keep], j[keep]
    return pred_ahead[i, j] == (fin[i] < fin[j])


def mcnemar(right_a, right_b):
    """Pairs only A called right vs pairs only B called right; exact two-sided binomial p-value."""
    from scipy.stats import binomtest
    a, b = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    return a, b, (binomtest(a, a + b).pvalue if a + b else 1.0)


def ahead_from_sims(sim):
    """i predicted ahead of j if i finishes ahead in more than half of the simulations."""
    pos = sim[0]
    m = pos.shape[1]
    p = np.array([[np.mean(pos[:, a] < pos[:, b]) for b in range(m)] for a in range(m)])
    return p > 0.5


def overtaking_index(d):
    """Per circuit, races before 2026: average number of places a classified driver gains or loses
    between start and finish (low = few overtakes = grid-dependent track)."""
    h = d[(d.year < YEAR) & d.finish_pos.notna()]
    per_race = (h.finish_pos - h.grid).abs().groupby([h.circuitId, h.raceId]).mean()
    return per_race.groupby("circuitId").agg(["mean", "size"]).rename(columns={"mean": "places_changed", "size": "past_races"})


def sessions(race_id):
    out = []
    for n in (1, 2, 3):
        f = pd.read_csv(RAW / f"f1db-races-free-practice-{n}-results.csv", usecols=["raceId"])
        if (f.raceId == race_id).any():
            out.append(f"FP{n}")
    return out


def run():
    d = build()
    ovt = overtaking_index(d)
    races26 = d[d.year == YEAR].drop_duplicates("raceId").sort_values("round")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, blocks = [], []
    for _, race in races26.iterrows():
        rnd = int(race["round"])
        past = d[(d.year < YEAR) | ((d.year == YEAR) & (d["round"] < rnd))]
        now = d[d.raceId == race.raceId].copy()
        prof = CarProfile().fit(past)
        tr, te = prof.transform(past), prof.transform(now).sort_values("grid").reset_index(drop=True)
        A = OrderModel().fit(tr, FEAT_A)
        B = OrderModel().fit(tr, FEAT_B)
        recent = past[past.year >= past.year.max() - 2]
        crash_rate = float(((recent.finish_pos.isna()) & (recent.dnf_mechanical == 0)).mean())
        p_dnf = np.clip(te.team_mech_dnf.to_numpy() + crash_rate, 0, 0.6)
        rng = np.random.default_rng(YEAR * 100 + rnd)
        posA = simulate(A.strength(te), p_dnf, rng)
        posB = simulate(B.strength(te), p_dnf, rng)
        sA, sB = summarise_sims(posA), summarise_sims(posB)

        real = te.finish_pos.to_numpy()
        grid = te.grid.to_numpy()
        tab = pd.DataFrame({
            "driver": te.driver_name, "team": te.team_name, "grid": grid.astype(int),
            "quali_gap_pct": te.quali_gap.round(2), "practice_gap_pct": te.practice_gap.round(2),
            "team_points_last5": te.team_points.round(1), "car_family": te.tier.map({0: "top", 1: "midfield", 2: "unreliable"}),
            "A_p_win": sA.p_win.round(3), "A_p_podium": sA.p_podium.round(3), "A_p_top10": sA.p_top10.round(3),
            "A_p_dnf": sA.p_dnf.round(3), "A_exp_pos": sA.exp_pos.round(1), "A_range80": sA.lo80.astype(str) + "-" + sA.hi80.astype(str),
            "B_pos": grid.astype(int), "Bsim_p_top10": sB.p_top10.round(3), "Bsim_exp_pos": sB.exp_pos.round(1),
            "real_finish": [str(int(x)) if x == x else "DNF" for x in real]})
        circ = race.circuitId
        tab.to_csv(OUT / f"{YEAR}_r{rnd:02d}_{circ}.csv", index=False)

        # --- scores --------------------------------------------------------
        top10 = (np.nan_to_num(real, nan=99) <= 10)
        pickA = (sA.p_top10.rank(ascending=False, method="first") <= 10).to_numpy()
        pickBs = (sB.p_top10.rank(ascending=False, method="first") <= 10).to_numpy()
        pickB = grid <= np.sort(grid)[9]
        rA = duel_right(real, ahead_from_sims(posA))
        rB = duel_right(real, grid[:, None] < grid[None, :])
        rBs = duel_right(real, ahead_from_sims(posB))
        duelA, duelB, duelBs, pairs = rA.mean(), rB.mean(), rBs.mean(), len(rA)
        onlyA, onlyB, p_mc = mcnemar(rA, rB)
        fin = ~np.isnan(real)
        winner = te.driver_name[np.nan_to_num(real) == 1]
        favA = te.driver_name[sA.p_win.idxmax()]
        inside = ((real >= sA.lo80) & (real <= sA.hi80))[fin].mean()        # finishers only
        o = ovt.loc[circ] if circ in ovt.index else None
        row = {"round": rnd, "grand_prix": race.gp_name, "circuit": circ, "circuit_type": race.circuit_type,
               "hard_to_overtake_list": circ in HARD_TO_OVERTAKE,
               "past_races_here": int(o["past_races"]) if o is not None else 0,
               "places_changed_history": round(float(o["places_changed"]), 2) if o is not None else None,
               "places_changed_this_race": round(float(np.abs(real[fin] - grid[fin]).mean()), 2),
               "starters": len(te), "retired": int((~fin).sum()), "pairs": pairs,
               "scorers_A": int(top10[pickA].sum()), "scorers_B": int(top10[pickB].sum()), "scorers_Bsim": int(top10[pickBs].sum()),
               "pairs_only_A_right": onlyA, "pairs_only_B_right": onlyB, "mcnemar_p": round(float(p_mc), 3),
               "duels_A": round(duelA, 4), "duels_B": round(duelB, 4), "duels_Bsim": round(duelBs, 4),
               "spearman_A": round(float(spearmanr(sA.exp_pos[fin], real[fin])[0]), 3),
               "spearman_B": round(float(spearmanr(grid[fin], real[fin])[0]), 3),
               "brier_top10_A": round(float(np.mean((sA.p_top10 - top10) ** 2)), 4),
               "brier_top10_Bsim": round(float(np.mean((sB.p_top10 - top10) ** 2)), 4),
               "winner": winner.iloc[0] if len(winner) else "", "pole": te.driver_name.iloc[0],
               "favourite_A": favA, "A_p_real_winner": round(float(sA.p_win[np.nan_to_num(real) == 1].sum()), 3),
               "real_inside_A_range80": round(float(inside), 3),
               "training_races": int(past.raceId.nunique()), "last_training_race": past.sort_values("date").gp_name.iloc[-1],
               "last_training_year": int(past.sort_values("date").year.iloc[-1]),
               "crash_rate": round(crash_rate, 3), "practice_sessions": "+".join(sessions(race.raceId)) or "none",
               "theta_A": dict(zip(FEAT_A, A.w.round(3).tolist())), "theta_Bsim": float(B.w[0])}
        row["better"] = "A" if duelA > duelB else ("B" if duelB > duelA else "tie")
        row["clear"] = bool(p_mc < 0.05)
        rows.append(row)
        blocks.append((row, tab))
        print(f"R{rnd:02d} {circ:<18} duels A {duelA:.3f}  B {duelB:.3f}  -> {row['better']}")

    S = pd.DataFrame(rows)
    S.drop(columns=["theta_A"]).to_csv(OUT / "summary.csv", index=False)
    stats = overall(S)
    json.dump({"races": rows, "overall": stats, "n_sims": N_SIMS}, open(OUT / "summary.json", "w"), indent=1, default=str)
    write_report(blocks, S, stats)
    figure(S)
    return S, stats


def overall(S):
    rng = np.random.default_rng(YEAR)
    gain = (S.duels_A - S.duels_B).to_numpy()
    boots = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(10_000)]
    hist = S.dropna(subset=["places_changed_history"])
    rho, p = spearmanr(hist.places_changed_history, hist.duels_A - hist.duels_B)
    rho_now, p_now = spearmanr(S.places_changed_this_race, S.duels_A - S.duels_B)
    hard = S[S.hard_to_overtake_list]
    return {
        "races": int(len(S)), "A_better": int((S.better == "A").sum()), "B_better": int((S.better == "B").sum()),
        "ties": int((S.better == "tie").sum()),
        "A_clearly_better": int(((S.better == "A") & S.clear).sum()), "B_clearly_better": int(((S.better == "B") & S.clear).sum()),
        "duels_A": float((S.duels_A * S.pairs).sum() / S.pairs.sum()), "duels_B": float((S.duels_B * S.pairs).sum() / S.pairs.sum()),
        "duels_Bsim": float((S.duels_Bsim * S.pairs).sum() / S.pairs.sum()),
        "gain_A_minus_B_pts": [100 * float(gain.mean()), 100 * float(np.percentile(boots, 2.5)), 100 * float(np.percentile(boots, 97.5))],
        "scorers_A": float(S.scorers_A.mean()), "scorers_B": float(S.scorers_B.mean()), "scorers_Bsim": float(S.scorers_Bsim.mean()),
        "brier_A": float(S.brier_top10_A.mean()), "brier_Bsim": float(S.brier_top10_Bsim.mean()),
        "real_inside_A_range80": float(S.real_inside_A_range80.mean()),
        "favourite_A_won": int((S.favourite_A == S.winner).sum()), "pole_won": int((S.pole == S.winner).sum()),
        "hard_list": {"races": int(len(hard)), "A_better": int((hard.better == "A").sum()), "B_better": int((hard.better == "B").sum()),
                      "ties": int((hard.better == "tie").sum()),
                      "duels_A": float(hard.duels_A.mean()) if len(hard) else None, "duels_B": float(hard.duels_B.mean()) if len(hard) else None},
        "overtaking_vs_gain_history": {"spearman": float(rho), "p_value": float(p), "races": int(len(hist))},
        "overtaking_vs_gain_this_race": {"spearman": float(rho_now), "p_value": float(p_now)},
    }


def pct(x):
    return f"{100 * x:.1f}%"


def write_report(blocks, S, st):
    L = ["# Model A vs Model B, race by race (2026)", "",
         f"Monte Carlo: {N_SIMS:,} simulated races per Grand Prix. Data: official results (F1DB snapshot "
         f"{(ROOT / 'data/raw/RETRIEVED_AT.txt').read_text().strip()}).", "",
         "- **Model A (full model):** grid, qualifying gap, practice gap, car performance (team points, last 5 races), car family (k-means: top / midfield / unreliable).",
         "- **Model B (grid rule):** finishing order = starting grid.",
         "- **Model B-sim:** model B made random (knows only the grid slot), simulated like A.",
         "- Every race is predicted with models re-trained on all races **before** it (2010 to the previous round).", "",
         "## Summary", "",
         f"- Model A better in **{st['A_better']}** races, model B in **{st['B_better']}**, tie in **{st['ties']}** (judged on duels called right).",
         f"- Clearly better (the pairs only one model got right differ significantly, p < 0.05): A in **{st['A_clearly_better']}** races, B in **{st['B_clearly_better']}**.",
         f"- Duels called right over the season: A **{pct(st['duels_A'])}**, B **{pct(st['duels_B'])}** (B-sim {pct(st['duels_Bsim'])}); "
         f"gain A-B {st['gain_A_minus_B_pts'][0]:+.1f} pts, 95% interval [{st['gain_A_minus_B_pts'][1]:+.1f}, {st['gain_A_minus_B_pts'][2]:+.1f}].",
         f"- Points scorers named per race: A {st['scorers_A']:.2f}, B {st['scorers_B']:.2f}, B-sim {st['scorers_Bsim']:.2f} (of 10).",
         f"- Top-10 probability error (Brier, lower = better): A {st['brier_A']:.3f}, B-sim {st['brier_Bsim']:.3f}.",
         f"- Real finish inside model A's 80% range (if he finishes): {pct(st['real_inside_A_range80'])} of finishers (target about 80%; higher = ranges too wide).",
         f"- Winner: model A's favourite won {st['favourite_A_won']} of {st['races']} races, the pole sitter {st['pole_won']}.",
         f"- Hard-to-overtake list (Monaco, Zandvoort, Hungaroring, Marina Bay, Madring): {st['hard_list']['races']} races, "
         f"A better {st['hard_list']['A_better']}, B better {st['hard_list']['B_better']}, tie {st['hard_list']['ties']}.",
         f"- Few overtakes = B does better? Spearman correlation between a circuit's past places changed and A's gain: "
         f"{st['overtaking_vs_gain_history']['spearman']:+.2f} (p = {st['overtaking_vs_gain_history']['p_value']:.2f}, {st['overtaking_vs_gain_history']['races']} races with history).", "",
         "| Rd | Grand Prix | Places changed (history) | Scorers A / B | Duels A | Duels B | Pairs only A / only B right | Better |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        h = "new track" if pd.isna(r.places_changed_history) else f"{r.places_changed_history:.1f} ({r.past_races_here} races)"
        L.append(f"| {r['round']} | {r.grand_prix} | {h} | {r.scorers_A} / {r.scorers_B} | {pct(r.duels_A)} | {pct(r.duels_B)} | {r.pairs_only_A_right} / {r.pairs_only_B_right}{' (p < 0.05)' if r.clear else ''} | **{r.better}** |")
    L += ["", "## Race by race", ""]
    for row, tab in blocks:
        hist = ("new circuit, no past race" if not row["past_races_here"]
                else f"{row['past_races_here']} races since 2010, drivers gained or lost {row['places_changed_history']:.1f} places on average")
        L += [f"### Round {row['round']}: {row['grand_prix']} ({row['circuit']}, {row['circuit_type'].lower()} circuit)", "",
              "**Data used for this Grand Prix**", "",
              f"- Trained on: {row['training_races']} races, 2010 to {row['last_training_race']} {row['last_training_year']}.",
              "- Grid: official starting grid after penalties (pit-lane start = last).",
              "- Qualifying gap: each driver's best qualifying lap vs pole, in %.",
              f"- Practice gap: best lap in {row['practice_sessions']} vs the fastest car, in %.",
              "- Car: team points per race (last 5 races) and mechanical failures (last 10) -> k-means family.",
              f"- Retirement chance: team mechanical-failure rate + {pct(row['crash_rate'])} (crashes and other, last 3 seasons).",
              f"- Track history: {hist}.", "",
              "| Grid | Driver | Team | Car | Quali gap | A: win | A: top 10 | A: retire | A: 80% range if finishing | B | **Real** |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, t in tab.iterrows():
            L.append(f"| {t.grid} | {t.driver} | {t.team} | {t.car_family} | {t.quali_gap_pct:.2f}% | {pct(t.A_p_win)} | {pct(t.A_p_top10)} | "
                     f"{pct(t.A_p_dnf)} | P{t.A_range80} | {t.B_pos} | **{t.real_finish}** |")
        L += ["", f"**Verdict:** points scorers named A {row['scorers_A']} / B {row['scorers_B']} of 10; duels called right "
              f"A {pct(row['duels_A'])} / B {pct(row['duels_B'])} ({row['pairs']} pairs; only A right {row['pairs_only_A_right']}, only B right {row['pairs_only_B_right']}, p = {row['mcnemar_p']:.2f}); winner {row['winner']} "
              f"(A's favourite: {row['favourite_A']}, pole: {row['pole']}; A gave the winner {pct(row['A_p_real_winner'])}). "
              f"Places changed in this race: {row['places_changed_this_race']:.1f}. **Better model here: {row['better']}.**", ""]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "montecarlo_2026.md").write_text("\n".join(L))


CODES = {"melbourne": "AUS", "shanghai": "CHN", "suzuka": "JPN", "miami": "MIA", "montreal": "CAN", "monaco": "MON",
         "catalunya": "BAR", "spielberg": "AUT", "silverstone": "GBR", "spa-francorchamps": "BEL", "hungaroring": "HUN",
         "zandvoort": "NED", "monza": "ITA", "madring": "MAD", "baku": "AZE", "sepang": "MAL", "marina-bay": "SIN",
         "austin": "USA", "mexico-city": "MEX", "interlagos": "BRA", "las-vegas": "LVG", "lusail": "QAT", "yas-marina": "ABU"}


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "font.size": 11})
    blue, grey, red = "#2a78d6", "#a8a8a8", "#c8102e"
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.28})
    x = np.arange(len(S))
    a.vlines(x, 100 * S.duels_B, 100 * S.duels_A, color="#dddddd", lw=3, zorder=1)
    a.scatter(x, 100 * S.duels_B, color=grey, s=36, label="Model B (grid)", zorder=2)
    a.scatter(x, 100 * S.duels_A, color=blue, s=36, label="Model A (full)", zorder=3)
    hard = S.hard_to_overtake_list.to_numpy()
    a.set_xticks(x, [CODES.get(c, c[:3].upper()) for c in S.circuit], rotation=90, fontsize=9)
    for t, h in zip(a.get_xticklabels(), hard):
        if h:
            t.set_color(red)
    a.set_ylabel("Duels called right (%)")
    a.set_title("(a) Each 2026 Grand Prix (red = hard to overtake)", loc="left", fontsize=11)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=10)
    a.grid(axis="y", alpha=0.3)
    h = S.dropna(subset=["places_changed_history"])
    b.axhline(0, color="#888888", lw=0.8)
    b.scatter(h.places_changed_history, 100 * (h.duels_A - h.duels_B),
              c=[red if v else blue for v in h.hard_to_overtake_list], s=36)
    for _, r in h.iterrows():
        if abs(r.duels_A - r.duels_B) < 0.02 and not r.hard_to_overtake_list:
            continue
        b.annotate(CODES.get(r.circuit, r.circuit[:3].upper()), (r.places_changed_history, 100 * (r.duels_A - r.duels_B)),
                   fontsize=8, xytext=(3, -9 if r.circuit in ("hungaroring", "monaco") else 3), textcoords="offset points")
    b.set_xlabel("Places changed per driver (past races)")
    b.set_ylabel("A minus B (pts)")
    b.set_title("(b) Fewer overtakes, smaller gain?", loc="left", fontsize=11)
    b.grid(alpha=0.3)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "figures" / "08_model_A_vs_B.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    run()
