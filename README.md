# NBA Stats Predictor

[Work in progress] Predicts a player's **points, rebounds and assists** before a game, using only
information available before tip-off. The project starts with a simple baseline that any
machine learning model has to beat.

## Results so far

Baseline: the player's average over his last 10 games. Scored on the 2024-25 season
(validation), regular season and playoffs.

| Group | Player-games | Points MAE | Rebounds MAE | Assists MAE |
|---|---:|---:|---:|---:|
| All players | 28,047 | 4.73 | 1.96 | 1.37 |
| Rotation players (averaging 20+ min) | 17,144 | 5.41 | 2.10 | 1.60 |

MAE is the mean absolute error: for all players, the points prediction misses by 4.73 on average.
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
python -m nba_predictor evaluate   # the table above
python -m nba_predictor predict "Nikola Jokic"

python -m pytest
```

## How it works

```
download.py  ->  games.py  ->  baseline.py  ->  evaluate.py
raw files        clean rows    predictions      MAE, RMSE, bias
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
- The baseline ignores the opponent, expected minutes and home advantage.
- A player's first game in the data cannot be predicted and is skipped (107 in validation).

## Roadmap

- [x] Data pipeline, time-based split and baseline
- [ ] Features and a first machine learning model
- [ ] Final test on 2025-26
- [ ] Live predictions from play-by-play data
- [ ] Web app

## Data

Box scores come from [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data),
which collects them from ESPN. The data is downloaded, not stored in this repository.
