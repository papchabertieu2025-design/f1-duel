"""Teacher's feedback, point 2: how grid dependent is each track, measured formally.

Uses the replay of every race 2011-2025 (f1duel.choose: model A trained on earlier races only,
simulated 10,000 times; model B = grid order) and adds, for every race, how closely the result
followed the grid.

  Grid dependence of a race   rho = Spearman correlation between grid and finishing position (finishers only)
  Gain of the full model      gain = pair accuracy of A - pair accuracy of B (points)
  Track class (formal)        95% bootstrap interval of the mean gain over the track's races:
                                 entirely below 0 -> grid-dependent   (the grid rule is better)
                                 entirely above 0 -> model-friendly   (the full model is better)
                                 contains 0       -> neutral
  Link                        linear regression  gain = b0 + b1 * rho  over all races (OLS, course session 2)

Usage: python -m f1duel.grid_dependence -> results/grid_dependence/*.csv, summary.json, figures/13_*, 14_*
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from .data import ROOT, build
from .choose import NAMES

OUT = ROOT / "results" / "grid_dependence"
MIN_RACES = 3


def run():
    d = build()
    B = pd.read_csv(ROOT / "results" / "choose" / "backtest_races.csv")
    B = B[B.year <= 2025].copy()
    fin = d[d.finish_pos.notna()]
    rho = fin.groupby("raceId").apply(lambda g: stats.spearmanr(g.grid, g.finish_pos)[0], include_groups=False).rename("rho")
    B = B.merge(rho, left_on="raceId", right_index=True)
    B["gain"] = 100 * (B.duels_A - B.duels_B)
    OUT.mkdir(parents=True, exist_ok=True)
    B.to_csv(OUT / "races.csv", index=False)

    rng = np.random.default_rng(2026)
    rows = []
    for c, g in B.groupby("circuitId"):
        if len(g) < MIN_RACES:
            continue
        x = g.gain.to_numpy()
        m = x[rng.integers(0, len(x), (10_000, len(x)))].mean(1)
        lo, hi = np.percentile(m, [2.5, 97.5])
        cls = "grid-dependent" if hi < 0 else ("model-friendly" if lo > 0 else "neutral")
        rows.append({"circuitId": c, "track": NAMES.get(c, c.replace("-", " ").title()), "races": len(g),
                     "years": f"{g.year.min()}-{g.year.max()}", "rho": round(float(g.rho.mean()), 3),
                     "places_changed": round(float(g.places_changed.mean()), 2),
                     "gain": round(float(x.mean()), 2), "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2),
                     "A_better": int((x > 0).sum()), "B_better": int((x < 0).sum()), "class": cls,
                     "on_2026_calendar": c in NAMES})
    T = pd.DataFrame(rows).sort_values("gain").reset_index(drop=True)
    T.to_csv(OUT / "tracks.csv", index=False)

    ols = stats.linregress(B.rho, B.gain)
    ols_t = stats.linregress(T.rho, T.gain)
    sp_t = stats.spearmanr(T.rho, T.gain)
    S = {"races": int(len(B)), "tracks": int(len(T)),
         "classes": T["class"].value_counts().to_dict(),
         "grid_dependent": T.loc[T["class"] == "grid-dependent", "track"].tolist(),
         "model_friendly": T.loc[T["class"] == "model-friendly", "track"].tolist(),
         "regression_races": {"slope": ols.slope, "slope_se": ols.stderr, "intercept": ols.intercept, "p": ols.pvalue, "r2": ols.rvalue ** 2},
         "regression_tracks": {"slope": ols_t.slope, "slope_se": ols_t.stderr, "p": ols_t.pvalue, "r2": ols_t.rvalue ** 2,
                               "spearman": sp_t[0], "spearman_p": sp_t[1]},
         "rho_overall_mean": float(B.rho.mean()), "most_grid_bound": T.sort_values("rho", ascending=False).head(5)[["track", "rho"]].to_dict("records"),
         "least_grid_bound": T.sort_values("rho").head(5)[["track", "rho"]].to_dict("records")}
    json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=float)
    figures(T, B, ols)
    print(json.dumps(S, indent=1, default=float))
    print(T.to_string())


def figures(T, B, ols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    col = {"grid-dependent": "#e07b2c", "model-friendly": "#2a6fdb", "neutral": "#9a9a9a"}
    fig, ax = plt.subplots(figsize=(3.4, 6.2))
    y = np.arange(len(T))
    ax.axvline(0, color="#222", lw=0.8)
    for yy, (_, r) in zip(y, T.iterrows()):
        ax.hlines(yy, r.ci_low, r.ci_high, color=col[r["class"]], lw=2, alpha=0.45)
        ax.scatter(r.gain, yy, s=22, color=col[r["class"]], zorder=3)
    ax.set_yticks(y, [f"{t} ({n})" for t, n in zip(T.track, T.races)], fontsize=6.6)
    ax.set_ylim(-0.8, len(T) - 0.2)
    ax.set_xlabel("Full model minus grid rule\n(pair accuracy, points, 95% CI)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in col.items()],
              frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures" / "13_track_classes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.axhline(0, color="#222", lw=0.8)
    ax.scatter(T.rho, T.gain, s=20, color=[col[c] for c in T["class"]], zorder=3)
    xs = np.linspace(T.rho.min() - 0.02, T.rho.max() + 0.02, 50)
    ax.plot(xs, ols.intercept + ols.slope * xs, color="#222", lw=1, ls="--")
    for _, r in T.iterrows():
        if r.circuitId in ("monaco", "las-vegas", "zandvoort", "hungaroring", "marina-bay", "baku", "spa-francorchamps", "austin"):
            ax.annotate(r.track.split(" (")[0], (r.rho, r.gain), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("Grid dependence ρ (grid vs finish, mean per track)")
    ax.set_ylabel("Full model − grid rule (points)")
    ax.grid(color="#eeeeee"); ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures" / "14_dependence_vs_gain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
