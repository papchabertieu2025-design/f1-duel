# Grid or Model? Machine learning against the starting grid in Formula 1, 2010–2026

Paul Chabert, Luis Díez, Eugenio Galdón Serrano. Machine Learning and Communication Skills, Bachelor in Applied
Mathematics, IE University, Fall 2026. Website: https://paulchabert.pythonanywhere.com

**Question.** Before a Grand Prix, the starting grid already forecasts the result. Can a model order the drivers
better on races it has never seen?

| Test (pairs of drivers in the right order) | Model A | Grid (model B) | Gain, with 95% bootstrap interval over races |
|---|---|---|---|
| 2020–2025, 131 races, each season predicted from earlier seasons | 76.8% | 75.5% | +1.3 pp (+0.3 to +2.3) |
| 2026, 20 races, each race predicted from earlier races | 80.8% | 78.2% | +2.6 pp (+0.6 to +5.0) |
| 310 replayed races of 2011–2025 | 77.0% | 75.3% | +1.7 pp (+1.1 to +2.2) |

Model A is a softmax ranking model (Plackett–Luce) with six features known before the start, and 10,000 simulated
races. Model B is the grid rule. Four other models (logistic regression, k-nearest neighbours, decision tree, random
forest) reach a similar accuracy. Monaco is the only track where the grid is clearly better.

## Data and provenance

One source: official Formula 1 results from [F1DB](https://github.com/f1db/f1db) (CC BY 4.0).
Snapshot `data/raw/f1db-csv.zip`, retrieved 14 November 2026 (after São Paulo, race 20 of 2026), with its SHA-256
checksum in `data/raw/f1db-csv.zip.sha256`. [VERIFICATION.md](VERIFICATION.md) records the comparison with
formula1.com made on 22 October 2026 on the snapshot of that date.

## Reproduce the results

Python 3.10. `pip install -r requirements.txt`, then, in this order:

| Step | Command | Writes |
|---|---|---|
| Data: unzip, check the checksum, build one row per start | `make data` | `data/processed/starts.csv` |
| Model A and the grid on each 2026 race | `python -m f1duel.montecarlo` | `results/montecarlo/` |
| Replay of every race since 2011, choice per track | `python -m f1duel.choose` | `results/choose/` |
| Grid dependence of each track | `python -m f1duel.grid_dependence` | `results/grid_dependence/` |
| The models, same tests (results cached per model) | `python -m f1duel.ml_benchmark run "<names>"`, then `python -m f1duel.ml_benchmark summary` | `results/ml/model_*.json`, `summary.json` |
| Feature importance, k of k-nearest neighbours, seasons | `python -m f1duel.ml_importance`, `python -m f1duel.ml_feedback` | `results/ml/importance.json`, `feedback.json` |
| One forecast order for model A, and where the pairs are | `python -m f1duel.one_order` | `results/ml/one_order.json` |
| Bootstrap intervals, check of the track rule | `python -m f1duel.uncertainty` | `results/ml/uncertainty.json` |
| Parameters quoted in the report | `python -m f1duel.report_params` | `results/ml/parameters.json` |
| Website data | `python -m f1duel.site_season`, `site_past`, `site_ml` | `app/*.json` |

Every random step has a fixed seed. The results files are committed, so each step can also be checked alone.

## Where the code is

- `f1duel/data.py`: features, all known before the start. `f1duel/model.py`: car families (k-means).
- `f1duel/montecarlo.py`: model A (`OrderModel`), the simulation, the score (pairs in the right order).
- `f1duel/ml_benchmark.py`: cross-validation on 2014–2019 and the two tests, for every model.
- `f1duel/one_order.py`: the single rule that reads model A's order (ahead in more than half of the simulations).
- `f1duel/uncertainty.py`, `f1duel/grid_dependence.py`, `f1duel/choose.py`: intervals and tracks.
- `app/`: the Flask website.

## How the project evolved

- October 2026: the proposal asked about the 2026 rule change (`f1duel/reset.py`), then the project became a
  comparison with the grid ("F1 Duel": `evaluate.py`, `tracks.py`, the notebooks). On 23 October the model was
  reduced to six features.
- November 2026: the softmax ranking model with simulation, the comparison of models, the replay of 310 races
  and the track rule. After feedback, five learned models were kept out of eleven.
- 30 November 2026: one way to read model A's order, bootstrap intervals, check of the track rule.

`GUIDE.md` and `TODO.md` describe the October version.

## Use of AI

The code, the website and the organisation of this repository were written with Claude (Anthropic, Claude Code),
at our direction. The report's declaration gives the details.
