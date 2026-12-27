# NBA Stats Predictor

[Work in progress] Predicts a player's **points, rebounds and assists** before a game, using only
information available before tip-off. The project starts with a simple baseline that any
machine learning model has to beat.

## Results so far

Mean absolute error (MAE) on the 2024-25 season (validation), regular season and playoffs:
28,047 player-games. Lower is better.

| Model | Points | Rebounds | Assists |
|---|---:|---:|---:|
| Baseline: average of the last 10 games | 4.727 | 1.965 | 1.368 |
| **Linear regression** | **4.706** | **1.957** | **1.364** |
| Random forest | 4.719 | 1.962 | 1.366 |
| Gradient boosting | 4.716 | 1.957 | 1.365 |

All three models beat the baseline, but only by a little: linear regression improves the points
error by 0.4%. All of them see only the player's own recent averages, which is mostly what the
baseline already uses. Better features should help more than a more complex model.

The 2025-26 test season stays unused until a final model has been chosen.

Predictions made before real games are logged in
[docs/live-predictions.md](docs/live-predictions.md).

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m nba_predictor download   # about 4 MB of box scores
python -m nba_predictor compare    # train the models: the table above
python -m nba_predictor evaluate   # the baseline in more detail
python -m nba_predictor test-idea playing_style   # measure one feature idea
python -m nba_predictor predict "Nikola Jokic"

python -m pytest
```

### With Docker

```bash
docker build -t nba-predictor .
docker run --rm -v "$(pwd)/data:/app/data" nba-predictor download
docker run --rm -v "$(pwd)/data:/app/data" nba-predictor compare
```

In the Windows Command Prompt, write `%cd%` instead of `$(pwd)`.

## How it works

```
download.py  ->  games.py  ->  baseline.py, models.py  ->  evaluate.py
raw files        clean rows    predictions                 MAE, RMSE, bias
```

| Split | Seasons | Used for |
|---|---|---|
| Train | 2021-22 to 2023-24 | fitting models |
| Validation | 2024-25 | comparing ideas |
| Test | 2025-26 | one final check |

The current season is only used to predict upcoming games.
The reasons behind these choices are in [docs/decisions.md](docs/decisions.md).

## Limitations

- Predictions assume that the player plays. Injuries and rest days are not predicted.
- The models ignore the opponent, injuries to teammates, rest and home advantage.
- A player's first game in the data cannot be predicted and is skipped (107 in validation).

## Roadmap

- [x] Data pipeline, time-based split and baseline
- [x] First machine learning models
- [ ] Better features: rest days, opponent, home advantage
- [ ] Final test on 2025-26
- [ ] Live predictions from play-by-play data
- [ ] Web app

## Data

Box scores come from [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data),
which collects them from ESPN. The data is downloaded, not stored in this repository.
