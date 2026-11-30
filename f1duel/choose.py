"""Part I - Model A or model B? Choose, for every track, from its own past races (2010 onwards).

  Model A  (full model): grid, qualifying gap, practice gap, car performance (team points, last 5 races),
                         car family (k-means: top / midfield / unreliable).
  Model B  (grid rule) : finishing order = starting grid.

Step 1  BACK-TEST. Every race from 2011 to the last race run is predicted as if it had not happened yet:
        model A is trained only on the races before it (2010 onwards), the race is simulated 10,000 times
        from its own starting grid and Saturday data, and A and B are scored against the real result.
        2010 is a warm-up season: training only (the model and the car figures need past races).
Step 2  CHOOSE. For each track: average gain of A over B in duels called right, over that track's past
        races, with a 95% bootstrap interval. Higher average wins; fewer than 3 past races -> A (default).
Step 3  CHECK THE RULE. Choices made with 2011-2019 only, applied to 2020-2025; choices made with
        2011-2025, applied to the 2026 races. Compared with "always A" and "always B".
Step 4  NEXT RACE. The choice for the next track + a forecast once the Saturday file is filled in.

Usage:
  python -m f1duel.choose                    back-test (resumes where it stopped) + choices + checks + report
  python -m f1duel.choose forecast 2026 21   Saturday night: forecast of round 21 with the chosen model
                                             (needs data/upcoming/2026_r21.csv: driverId, grid, quali_time_s, practice_time_s)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import ROOT, build
from .model import CarProfile
from .montecarlo import CODES, FEAT_A, N_SIMS, OrderModel, ahead_from_sims, duel_right, simulate, summarise_sims

FIRST_TEST = 2011          # 2010 = warm-up (training only)
YEAR = 2026
MIN_RACES = 3              # fewer past races at a track -> no choice from data, model A by default
OUT = ROOT / "results" / "choose"
CACHE = OUT / "backtest"
NAMES = {"melbourne": "Melbourne (Australia)", "shanghai": "Shanghai (China)", "suzuka": "Suzuka (Japan)",
         "miami": "Miami", "montreal": "Montréal (Canada)", "monaco": "Monaco", "catalunya": "Barcelona",
         "spielberg": "Spielberg (Austria)", "silverstone": "Silverstone (Britain)", "spa-francorchamps": "Spa (Belgium)",
         "hungaroring": "Hungaroring (Hungary)", "zandvoort": "Zandvoort (Netherlands)", "monza": "Monza (Italy)",
         "madring": "Madring (Madrid)", "baku": "Baku (Azerbaijan)", "sepang": "Sepang (Bahrain GP 2026)",
         "marina-bay": "Marina Bay (Singapore)", "austin": "Austin (USA)", "mexico-city": "Mexico City",
         "interlagos": "Interlagos (São Paulo)", "las-vegas": "Las Vegas", "lusail": "Lusail (Qatar)",
         "yas-marina": "Yas Marina (Abu Dhabi)"}


# --------------------------------------------------------------------------- one race
def predict(past, now, seed, n=N_SIMS):
    """Train model A on `past` only, simulate the race `now` n times."""
    prof = CarProfile().fit(past)
    tr, te = prof.transform(past), prof.transform(now).sort_values("grid").reset_index(drop=True)
    A = OrderModel().fit(tr, FEAT_A)
    recent = past[past.year >= past.year.max() - 2]
    crash = float(((recent.finish_pos.isna()) & (recent.dnf_mechanical == 0)).mean())
    p_dnf = np.clip(te.team_mech_dnf.to_numpy() + crash, 0, 0.6)
    sim = simulate(A.strength(te), p_dnf, np.random.default_rng(seed), n)
    return te, sim, A, crash


def score(te, sim):
    real, grid = te.finish_pos.to_numpy(), te.grid.to_numpy()
    rA = duel_right(real, ahead_from_sims(sim))
    rB = duel_right(real, grid[:, None] < grid[None, :])
    s = summarise_sims(sim)
    top10 = np.nan_to_num(real, nan=99) <= 10
    pickA = (s.p_top10.rank(ascending=False, method="first") <= 10).to_numpy()
    pickB = (pd.Series(grid).rank(method="first") <= 10).to_numpy()
    fin = ~np.isnan(real)
    return {"starters": int(len(te)), "retired": int((~fin).sum()), "pairs": int(len(rA)),
            "right_A": int(rA.sum()), "right_B": int(rB.sum()),
            "only_A": int((rA & ~rB).sum()), "only_B": int((~rA & rB).sum()),
            "duels_A": float(rA.mean()), "duels_B": float(rB.mean()),
            "scorers_A": int(top10[pickA].sum()), "scorers_B": int(top10[pickB].sum()),
            "places_changed": float(np.abs(real[fin] - grid[fin]).mean())}


# --------------------------------------------------------------------------- step 1
def backtest(d, budget_s=None):
    """Walk forward through every race since FIRST_TEST. One file per race (resumes if interrupted)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    races = d[d.year >= FIRST_TEST].drop_duplicates("raceId").sort_values(["date", "raceId"])
    for _, r in races.iterrows():
        f = CACHE / f"{int(r.raceId)}.json"
        if f.exists():
            continue
        if budget_s and time.time() - t0 > budget_s:
            return False
        past = d[d.date < r.date]
        te, sim, _, crash = predict(past, d[d.raceId == r.raceId], seed=int(r.raceId))
        row = {"raceId": int(r.raceId), "year": int(r.year), "round": int(r["round"]), "date": str(r.date.date()),
               "gp_name": r.gp_name, "circuitId": r.circuitId, "circuit_type": r.circuit_type,
               "training_races": int(past.raceId.nunique()), "crash_rate": round(crash, 4), **score(te, sim)}
        json.dump(row, open(f, "w"))
    return True


def load_backtest():
    return pd.DataFrame([json.load(open(f)) for f in sorted(CACHE.glob("*.json"))]).sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- step 2
def bootstrap_ci(x, rng, n=10_000):
    x = np.asarray(x)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def decide(B, last_year, circuits=None):
    """One row per track: evidence from its races in FIRST_TEST..last_year, and the model chosen."""
    rng = np.random.default_rng(YEAR)
    H = B[B.year <= last_year]
    circuits = circuits if circuits is not None else sorted(H.circuitId.unique())
    rows = []
    for c in circuits:
        g = H[H.circuitId == c]
        n = len(g)
        gain = (g.duels_A - g.duels_B).to_numpy()
        row = {"circuitId": c, "track": NAMES.get(c, c), "past_races": n,
               "years": f"{g.year.min()}-{g.year.max()}" if n else "",
               "places_changed": round(float(g.places_changed.mean()), 2) if n else None,
               "races_A_better": int((gain > 0).sum()), "races_B_better": int((gain < 0).sum()), "races_tied": int((gain == 0).sum()),
               "pairs": int(g.pairs.sum()), "only_A": int(g.only_A.sum()), "only_B": int(g.only_B.sum()),
               "duels_A": float(g.right_A.sum() / g.pairs.sum()) if n else None,
               "duels_B": float(g.right_B.sum() / g.pairs.sum()) if n else None,
               "gain_pts": round(100 * float(gain.mean()), 2) if n else None, "ci_low": None, "ci_high": None}
        if n >= MIN_RACES:
            lo, hi = bootstrap_ci(gain, rng)
            row["ci_low"], row["ci_high"] = round(100 * lo, 2), round(100 * hi, 2)
            row["choice"] = "A" if gain.mean() >= 0 else "B"
            row["confidence"] = "clear" if (lo > 0 or hi < 0) else "leaning"
        else:
            row["choice"], row["confidence"] = "A", "default (fewer than 3 past races)"
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- step 3
def check(B, choices, years):
    """Apply the choices to the races of `years` (never used to make them)."""
    rng = np.random.default_rng(YEAR + 1)
    T = B[B.year.isin(years)].copy()
    T["choice"] = T.circuitId.map(choices.set_index("circuitId").choice).fillna("A")
    T["right_chosen"] = np.where(T.choice == "A", T.right_A, T.right_B)
    per_race = (T.right_chosen - T.right_A) / T.pairs
    lo, hi = bootstrap_ci(per_race, rng)
    tot = T.pairs.sum()
    return {"years": f"{min(years)}-{max(years)}", "races": int(len(T)), "races_using_B": int((T.choice == "B").sum()),
            "always_B": float(T.right_B.sum() / tot), "always_A": float(T.right_A.sum() / tot),
            "chosen": float(T.right_chosen.sum() / tot),
            "chosen_minus_A_pts": [100 * float(per_race.mean()), 100 * lo, 100 * hi],
            "scorers_A": float(T.scorers_A.mean()), "scorers_B": float(T.scorers_B.mean()),
            "scorers_chosen": float(np.where(T.choice == "A", T.scorers_A, T.scorers_B).mean()),
            "B_races": T.loc[T.choice == "B", ["year", "gp_name", "duels_A", "duels_B"]].round(4).to_dict("records")}


def overtaking_test(B, last_year):
    """Formal version of 'Monaco is grid dependent': across tracks, do fewer overtakes mean a smaller gain for A?"""
    H = B[B.year <= last_year]
    per = H.groupby("circuitId").agg(n=("raceId", "size"), places=("places_changed", "mean"),
                                     gain=("duels_A", "mean"), gb=("duels_B", "mean"))
    per = per[per.n >= MIN_RACES]
    rho, p = spearmanr(per.places, per.gain - per.gb)
    rho_r, p_r = spearmanr(H.places_changed, H.duels_A - H.duels_B)
    low = H.places_changed <= H.places_changed.quantile(0.25)
    return {"tracks": int(len(per)), "spearman_tracks": float(rho), "p_tracks": float(p),
            "races": int(len(H)), "spearman_races": float(rho_r), "p_races": float(p_r),
            "gain_quiet_quarter_pts": 100 * float((H.duels_A - H.duels_B)[low].mean()),
            "gain_other_pts": 100 * float((H.duels_A - H.duels_B)[~low].mean()),
            "quiet_quarter_cut": float(H.places_changed.quantile(0.25))}


# --------------------------------------------------------------------------- figures
def figures(dec26, checks, per_track):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "font.size": 11})
    blue, grey, ink = "#2a78d6", "#8c8c8c", "#222222"

    # Figure 9: the choice for every 2026 track
    D = dec26.copy()
    D["order"] = D.gain_pts.fillna(-99)
    D = D.sort_values("order").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    ax.axvline(0, color=ink, lw=0.8)
    for i, r in D.iterrows():
        col = blue if r.choice == "A" else grey
        if r.past_races == 0:
            ax.text(0.3, i, "no past race: A by default", va="center", fontsize=9, color=grey, style="italic")
            continue
        if r.ci_low is not None and not pd.isna(r.ci_low):
            ax.hlines(i, r.ci_low, r.ci_high, color=col, lw=2, alpha=0.45)
        filled = r.confidence == "clear"
        ax.scatter(r.gain_pts, i, s=46, color=col if filled else "white", edgecolor=col, linewidth=1.6, zorder=3)
    ax.set_yticks(range(len(D)), [f"{t}  ({n})" for t, n in zip(D.track, D.past_races)], fontsize=9.5)
    ax.set_ylim(-0.8, len(D) - 0.4)
    ax.set_xlabel("Gain of model A over model B, duels called right (points)")
    ax.set_title("Which model for each 2026 track? (past races in brackets)", loc="left", fontsize=11)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=blue, label="A chosen, clear"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=blue, label="A chosen, leaning"),
                       Line2D([], [], marker="o", ls="", color=grey, label="B chosen, clear"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=grey, label="B chosen, leaning")],
              frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "figures" / "09_choice_per_track.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 10: (a) does the rule work?  (b) fewer overtakes, smaller gain?
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.35})
    labels = ["Always B\n(grid)", "Always A\n(full)", "Chosen\nper track"]
    for k, (name, c) in enumerate(checks.items()):
        vals = [100 * c["always_B"], 100 * c["always_A"], 100 * c["chosen"]]
        yrs = c["years"] if c["years"].split("-")[0] != c["years"].split("-")[1] else c["years"].split("-")[0]
        a.plot(range(3), vals, marker="o", color=[blue, ink][k], lw=1.2, label=f"tested on {yrs} ({c['races']} races)")
        for x, v in enumerate(vals):
            a.annotate(f"{v:.1f}", (x, v), xytext=(0, 6 if k == 0 else -13), textcoords="offset points",
                       ha="center", fontsize=9, color=[blue, ink][k])
    a.set_xticks(range(3), labels)
    a.set_xlim(-0.4, 2.4)
    a.set_ylabel("Duels called right (%)")
    a.set_title("(a) Does the choice rule work?", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9, loc="lower right")
    a.grid(axis="y", alpha=0.3)
    P = per_track
    b.axhline(0, color=ink, lw=0.8)
    b.scatter(P.places, 100 * (P.gain - P.gb), s=30, color=[blue if c in NAMES else "#bbbbbb" for c in P.index], zorder=3)
    for c, r in P.iterrows():
        if c in ("monaco", "hungaroring", "marina-bay", "zandvoort", "monza", "baku", "catalunya", "las-vegas", "austin"):
            b.annotate(CODES.get(c, c[:3].upper()), (r.places, 100 * (r.gain - r.gb)), xytext=(4, -10 if c == "hungaroring" else 3),
                       textcoords="offset points", fontsize=8)
    from matplotlib.lines import Line2D
    b.legend(handles=[Line2D([], [], marker="o", ls="", color=blue, label="on the 2026 calendar"),
                      Line2D([], [], marker="o", ls="", color="#bbbbbb", label="other tracks")], frameon=False, fontsize=9, loc="lower right")
    b.set_xlabel("Places gained or lost per driver (average)")
    b.set_ylabel("Gain of A over B (points)")
    b.set_title("(b) Fewer overtakes, smaller gain? (one dot = one track)", loc="left", fontsize=11)
    b.grid(alpha=0.3)
    for ax_ in (a, b):
        ax_.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "figures" / "10_choice_check.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- run everything
def calendar():
    races = pd.read_csv(ROOT / "data" / "raw" / "f1db" / "f1db-races.csv")
    return races[races.year == YEAR].sort_values("round")[["round", "circuitId", "date"]]


def run(budget_s=None):
    d = build()
    done = backtest(d, budget_s)
    if not done:
        n = len(list(CACHE.glob("*.json")))
        print(f"back-test paused after {n} races: run the same command again to continue")
        return None
    B = load_backtest()
    B.to_csv(OUT / "backtest_races.csv", index=False)
    cal = calendar()
    run_rounds = set(d[d.year == YEAR]["round"])
    nxt = cal[~cal["round"].isin(run_rounds)].iloc[0]

    dec26 = decide(B, YEAR - 1, list(cal.circuitId))
    dec26.insert(0, "round", list(cal["round"]))
    dec26.to_csv(OUT / "choice_per_track_2026.csv", index=False)
    dec19 = decide(B, 2019)
    checks = {"past": check(B, dec19, range(2020, 2026)), "2026": check(B, dec26, [YEAR])}
    ovt = overtaking_test(B, YEAR - 1)
    H = B[B.year <= YEAR - 1]
    per_track = H.groupby("circuitId").agg(n=("raceId", "size"), places=("places_changed", "mean"),
                                           gain=("duels_A", "mean"), gb=("duels_B", "mean"))
    per_track = per_track[per_track.n >= MIN_RACES]
    rng = np.random.default_rng(YEAR + 2)
    g_all = (H.duels_A - H.duels_B).to_numpy()
    overall = {"races": int(len(H)), "first_year": FIRST_TEST, "last_year": YEAR - 1,
               "duels_A": float(H.right_A.sum() / H.pairs.sum()), "duels_B": float(H.right_B.sum() / H.pairs.sum()),
               "gain_pts": [100 * float(g_all.mean()), *[100 * v for v in bootstrap_ci(g_all, rng)]],
               "races_A_better": int((g_all > 0).sum()), "races_B_better": int((g_all < 0).sum()),
               "scorers_A": float(H.scorers_A.mean()), "scorers_B": float(H.scorers_B.mean()),
               "tracks": int(H.circuitId.nunique())}
    S = {"overall_2011_2025": overall, "choices_2026": dec26.to_dict("records"), "checks": checks,
         "overtaking": ovt, "next_race": {"round": int(nxt["round"]), "circuitId": nxt.circuitId, "date": nxt.date},
         "n_sims": N_SIMS, "min_races": MIN_RACES}
    json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=str)
    figures(dec26, checks, per_track)
    write_report(S, dec26, B)
    print(json.dumps({"overall": overall, "checks": {k: {kk: v[kk] for kk in ("always_A", "always_B", "chosen", "races_using_B")}
                                                     for k, v in checks.items()}, "overtaking": ovt}, indent=1))
    return S


# --------------------------------------------------------------------------- the readable report
def pct(x):
    return f"{100 * x:.1f}%"


def write_report(S, D, B):
    o, c1, c2, ov, nx = S["overall_2011_2025"], S["checks"]["past"], S["checks"]["2026"], S["overtaking"], S["next_race"]
    nrow = D[D["round"] == nx["round"]].iloc[0]
    nB = int((D.choice == "B").sum())
    snap = (ROOT / "data" / "raw" / "RETRIEVED_AT.txt").read_text().strip()
    L = [
        "# Part I: Model A or model B? A choice for every track, made from its past races",
        "",
        f"*Generated by `python -m f1duel.choose` from the official results (F1DB snapshot {snap}). Every number below comes from `results/choose/`.*",
        "",
        "## 1. The question",
        "",
        "Before a Grand Prix, which forecast should we trust: our full model (A), or simply the starting grid (B)?",
        "We answer it **track by track**, using only the past races at that track, and we check that the answer "
        "would have been right on races it never saw.",
        "",
        "## 2. The two models",
        "",
        "| | Model A: full model | Model B: grid rule |",
        "|---|---|---|",
        "| What it says | Each driver gets a strength score from 6 facts known on Saturday night | Drivers finish in their starting order |",
        "| Information used | grid position; qualifying gap to pole (%); best practice lap gap (%); car performance = team points per race over the last 5 races; car family from k-means (top / midfield / unreliable) | grid position only |",
        "| Learned from data? | Yes: the weights θ are fitted on past finishing orders | No: nothing to fit |",
        "| Output | 10,000 simulated races → chance to win, podium, top 10, retire, likely position | One finishing order |",
        "",
        "**Why these two.** B is the baseline the professor asked for: if a model cannot beat the grid, it is useless. "
        "A adds what the grid ignores: how fast the driver really was (qualifying and practice gaps) and how good and reliable the car is.",
        "",
        "## 3. The data",
        "",
        "- **One source:** the official race results stored in F1DB (github.com/f1db/f1db), checked against formula1.com (see VERIFICATION.md).",
        f"- **Period:** 2010 to the last race run (São Paulo 2026). 2010 is used **only to train** (a warm-up season): the model and the car figures need past races. "
        f"Predicted and scored: **{len(B)} races** from {FIRST_TEST} to 2026, on {B.circuitId.nunique()} tracks.",
        "- **For each predicted race, only what was known before it:** the grid, qualifying and practice times of that weekend; "
        "team points over the 5 previous races; mechanical failures over the 10 previous races.",
        "- **Reality:** the official classification of that race.",
        "",
        "## 4. Method, step by step",
        "",
        "**Step 1: replay the past (back-test).** For every race since 2011, in date order:",
        "1. Train model A on **every race before it** (2010 → previous race). Nothing from the race itself.",
        "2. Simulate the race **10,000 times** from its real starting grid and Saturday data:",
        "   - each driver may retire (his team's mechanical-failure rate + the crash rate of the last 3 seasons);",
        "   - the others are ordered at random, stronger drivers more often ahead (winner drawn first, then P2 among the rest, … = the course's softmax, repeated).",
        "3. Score both models against the real result.",
        "",
        "**How a model is scored: duels.** Take every pair of drivers in the race (about 200 pairs). "
        "Model A says *X ahead of Y* if X finished ahead in more than half of the simulations; model B says *X ahead of Y* if X started ahead. "
        "The **duel score** is the share of pairs where the model was right. "
        "We use duels rather than only the top 10 because they use the whole result (200 checks per race instead of 10), so the comparison is far less noisy. "
        "Points scorers named (out of 10) are reported too.",
        "",
        "**Step 2: choose per track.** For each track we take its past races and compute the **gain** = duel score of A − duel score of B, race by race. Then:",
        "- **Rule:** choose the model with the higher average gain over the track's past races. "
        f"With fewer than {MIN_RACES} past races there is not enough evidence: we use **A**, the better model overall.",
        "- **Confidence:** a 95% interval for the average gain, by bootstrap over the track's races (re-draw its races with replacement 10,000 times). "
        "If the interval does not contain 0 the choice is **clear**, otherwise it is **leaning**.",
        "",
        "**Step 3: check that the rule works**, on races it never saw:",
        "- choices made from **2011–2019 only**, then applied to every race of **2020–2025**;",
        "- choices made from **2011–2025**, then applied to the **2026** races already run.",
        "",
        "Each time we compare three strategies: always B, always A, and the model chosen per track.",
        "",
        "## 5. Results",
        "",
        f"### 5.1 Over all past races ({o['first_year']}–{o['last_year']}, {o['races']} races, {o['tracks']} tracks)",
        "",
        f"- Duels called right: **A {pct(o['duels_A'])}**, **B {pct(o['duels_B'])}**: "
        f"A gains {o['gain_pts'][0]:+.1f} points on average (95% interval {o['gain_pts'][1]:+.1f} to {o['gain_pts'][2]:+.1f}).",
        f"- A was better in {o['races_A_better']} races, B in {o['races_B_better']} (the rest tied).",
        f"- Points scorers named per race: A {o['scorers_A']:.2f}, B {o['scorers_B']:.2f} out of 10.",
        "",
        "### 5.2 The choice for every 2026 track",
        "",
        "Figure: `figures/09_choice_per_track.png`.",
        "",
        "| Rd | Track | Past races | Places changed* | Races A / B better | Gain of A [95% interval] | **Choice** | Confidence |",
        "|---|---|---|---|---|---|---|---|"]
    for _, r in D.iterrows():
        pc = "–" if r.places_changed is None or pd.isna(r.places_changed) else f"{r.places_changed:.1f}"
        gain = "–" if r.gain_pts is None or pd.isna(r.gain_pts) else (
            f"{r.gain_pts:+.1f}" + ("" if r.ci_low is None or pd.isna(r.ci_low) else f" [{r.ci_low:+.1f}, {r.ci_high:+.1f}]"))
        yrs = f"{r.past_races} ({r.years})" if r.past_races else "0"
        L.append(f"| {r['round']} | {r.track} | {yrs} | {pc} | {r.races_A_better} / {r.races_B_better} | {gain} | **{r.choice}** | {r.confidence} |")
    L += ["",
          "*Places changed = average number of places a driver gained or lost between start and finish at that track (low = few overtakes).",
          "",
          f"**Reading it.** Model B is chosen on **{nB}** of the {len(D)} tracks of 2026: "
          + ", ".join(D.loc[D.choice == "B", "track"]) + ". "
          "Everywhere else the full model has the better record, clearly so on "
          + ", ".join(D.loc[(D.choice == "A") & (D.confidence == "clear"), "track"]) + ". "
          "Most tracks are *leaning*: A is ahead on average, but one or two unusual races could change the average. "
          "Spa's interval is wide because of 2021, when rain limited the race to a few laps behind the safety car and the result was simply the grid.",
          "",
          "### 5.3 Does the choice rule work?",
          "",
          "Figure: `figures/10_choice_check.png` (a).",
          "",
          "| Test | Races | Races where B was chosen | Always B | Always A | **Chosen per track** | Chosen − always A [95% interval] |",
          "|---|---|---|---|---|---|---|"]
    for c in (c1, c2):
        g = c["chosen_minus_A_pts"]
        L.append(f"| choices from {('2011–2019' if c is c1 else '2011–2025')}, tested on {c['years'].replace('2026-2026', '2026')} | {c['races']} | {c['races_using_B']} | "
                 f"{pct(c['always_B'])} | {pct(c['always_A'])} | **{pct(c['chosen'])}** | {g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}] |")
    L += ["",
          f"Points scorers named per race, 2020–2025: always B {c1['scorers_B']:.2f}, always A {c1['scorers_A']:.2f}, chosen {c1['scorers_chosen']:.2f}. "
          f"2026: always B {c2['scorers_B']:.2f}, always A {c2['scorers_A']:.2f}, chosen {c2['scorers_chosen']:.2f}.",
          "",
          "### 5.4 Grid dependence, measured formally",
          "",
          "Figure: `figures/10_choice_check.png` (b).",
          "",
          f"- Across the {ov['tracks']} tracks with at least {MIN_RACES} races (2011–2025): Spearman correlation between a track's overtaking "
          f"(places changed) and A's gain = **{ov['spearman_tracks']:+.2f}** (p = {ov['p_tracks']:.3f}).",
          f"- Across the {ov['races']} races themselves: **{ov['spearman_races']:+.2f}** (p = {ov['p_races']:.2g}).",
          f"- In the quietest quarter of races (at most {ov['quiet_quarter_cut']:.1f} places changed per driver), A gains "
          f"{ov['gain_quiet_quarter_pts']:+.1f} points over B; in the other races {ov['gain_other_pts']:+.1f} points.",
          "",
          "## 6. The next race",
          "",
          f"**Round {nx['round']}, {nrow.track}, {nx['date']}.** Past races at this track: {nrow.past_races}"
          + (f" ({nrow.years}); gain of A {nrow.gain_pts:+.1f} points" if nrow.past_races else "")
          + (f" [95% interval {nrow.ci_low:+.1f}, {nrow.ci_high:+.1f}]" if nrow.ci_low is not None and not pd.isna(nrow.ci_low) else "")
          + f". **Chosen model: {nrow.choice}** ({nrow.confidence}).",
          "",
          "What to do on Saturday night, after qualifying:",
          f"1. Copy `data/upcoming/TEMPLATE_{YEAR}_r{nx['round']:02d}.csv` to `data/upcoming/{YEAR}_r{nx['round']:02d}.csv`, check the driver list, "
          "and fill in from formula1.com: `grid` (official starting position), `quali_time_s` (best qualifying lap, seconds), `practice_time_s` (best practice lap, seconds).",
          f"2. Run `python -m f1duel.choose forecast {YEAR} {nx['round']}`.",
          f"3. Commit `forecasts/` to GitHub **before the race**: the commit time proves the forecast came first.",
          "",
          "## 7. Limits (say them before the professor does)",
          "",
          "- **Few races per track.** A track hosts one race a year, so even 15 past races is a small sample; that is why every choice comes with a confidence label.",
          "- **Tracks change.** New surfaces, layouts, cars and rules (2014, 2017, 2022, 2026) can make a track's past less relevant.",
          "- **New tracks** (Madring) have no history: model A is used by default.",
          "- **The simulation is a little too cautious:** real finishing positions fall inside the model's 80% range more often than 80% of the time.",
          "- **Duels count every pair equally:** a mistake about P1 vs P2 weighs the same as one about P19 vs P20.",
          ""]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "part1_choose_A_or_B.md").write_text("\n".join(L))


# --------------------------------------------------------------------------- Saturday night
def forecast(year, rnd, path=None):
    S = json.load(open(OUT / "summary.json"))
    dec = pd.DataFrame(S["choices_2026"]).set_index("round")
    choice = dec.loc[rnd]
    d = build(upcoming=(year, rnd), upcoming_file=path)
    now = d[d.upcoming == 1]
    if now.grid.isna().any():
        raise SystemExit("grid missing for some drivers: fill data/upcoming/<year>_r<round>.csv after qualifying")
    past = d[d.upcoming == 0]
    te, sim, _, _ = predict(past, now, seed=year * 100 + rnd)
    s = summarise_sims(sim)
    out = pd.DataFrame({"driver": te.driver_name, "team": te.team_name, "grid": te.grid.astype(int),
                        "A_p_win": s.p_win.round(3), "A_p_podium": s.p_podium.round(3), "A_p_top10": s.p_top10.round(3),
                        "A_p_retire": s.p_dnf.round(3), "A_expected_pos": s.exp_pos.round(1),
                        "A_range80_if_finishing": "P" + s.lo80.astype(str) + "-" + s.hi80.astype(str),
                        "A_order": s.exp_pos.rank(method="first").astype(int), "B_order": te.grid.rank(method="first").astype(int)})
    out["chosen_model"] = choice.choice
    out["predicted_order"] = out.A_order if choice.choice == "A" else out.B_order
    f = ROOT / "forecasts" / f"{year}_r{rnd:02d}_choice_montecarlo.csv"
    out.sort_values("predicted_order").to_csv(f, index=False)
    print(f"Round {rnd} ({choice.track}): chosen model {choice.choice} ({choice.confidence}) -> {f}")
    print(out.sort_values("predicted_order").to_string(index=False))
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "forecast":
        forecast(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        budget = float(sys.argv[1]) if len(sys.argv) > 1 else None
        run(budget)
