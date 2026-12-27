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
| **Linear regression** | **4.647** | 1.932 | 1.353 |
| Random forest | 4.650 | 1.928 | 1.355 |
| Gradient boosting | 4.650 | **1.924** | 1.353 |

With only the player's own averages, the best points error was 4.706. Adding one basketball idea,
how many rebounds his available teammates usually take, improved it almost three times as much as
switching from the baseline to machine learning did. The ideas come from my own experience as a
university basketball player, and every test is logged in [docs/experiments.md](docs/experiments.md).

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
python -m nba_predictor test-idea rebounding_teammates   # measure one feature idea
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
- The models ignore the opponent, rest and home advantage.
- A player's first game in the data cannot be predicted and is skipped (107 in validation).

## Roadmap

- [x] Data pipeline, time-based split and baseline
- [x] First machine learning models
- [ ] Better features from basketball ideas (in progress)
- [ ] Final test on 2025-26
- [ ] Live predictions from play-by-play data
- [ ] Web app

## Data

Box scores come from [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data),
which collects them from ESPN. The data is downloaded, not stored in this repository.
