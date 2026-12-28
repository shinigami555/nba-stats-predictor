"""Command line interface: download, evaluate, predict."""

import argparse
import sys

import pandas as pd
import requests

from nba_predictor.baseline import find_player, predict_next_game, predict_past_games
from nba_predictor.config import ALL_SEASONS, BASELINE_WINDOW, RAW_DIR, SPLITS, TARGETS
from nba_predictor.download import download_assisted_baskets, download_season
from nba_predictor.evaluate import evaluate
from nba_predictor.features import IDEAS, KEPT_IDEAS
from nba_predictor.games import load_games


def run_download(args: argparse.Namespace) -> None:
    for season in ALL_SEASONS:
        path = download_season(season, RAW_DIR, force=args.force)
        print(f"{season - 1}-{season % 100}: {path}")
        path = download_assisted_baskets(season, RAW_DIR, force=args.force)
        print(f"         {path}")


def run_evaluate(args: argparse.Namespace) -> None:
    seasons = SPLITS[args.split]
    history = [season for season in ALL_SEASONS if season <= max(seasons)]
    games = load_games(history, RAW_DIR)
    results, skipped = evaluate(games, predict_past_games(games), seasons)

    print(f"Baseline: average of the last {BASELINE_WINDOW} games, on the {args.split} split")
    for name, (count, scores) in results.items():
        print(f"\n{name}: {count:,} player-games\n{scores.round(2).to_string()}")
    print(f"\nSkipped {skipped} games by players with no earlier game")


def run_compare(args: argparse.Namespace) -> None:
    """Train every model on the train split and compare them on the validation split."""
    # Imported here because scikit-learn is slow to load and only this command needs it.
    from nba_predictor.models import MODELS, train_and_predict

    games = load_games(SPLITS["train"] + SPLITS["validation"], RAW_DIR)
    predictions = {"Baseline (last 10)": predict_past_games(games)}
    for name in MODELS:
        print(f"Training: {name}")
        predictions[name] = train_and_predict(games, name, SPLITS["train"])

    tables = {}
    for model, predicted in predictions.items():
        results, _ = evaluate(games, predicted, SPLITS["validation"])
        for group, (count, scores) in results.items():
            row = pd.concat({m: scores.loc[TARGETS, m] for m in ["MAE", "RMSE", "bias"]})
            tables.setdefault((group, count), {})[model] = row

    for (group, count), rows in tables.items():
        table = pd.DataFrame(rows).T
        print(f"\n{group}: {count:,} player-games")
        for metric in ["MAE", "RMSE", "bias"]:
            print(f"\n{metric}\n{table[metric].round(3).to_string()}")


def run_test_idea(args: argparse.Namespace) -> None:
    """Compare the validation MAE without and with one idea, next to the other kept ideas."""
    from nba_predictor.models import MODELS, train_and_predict

    others = tuple(idea for idea in KEPT_IDEAS if idea != args.idea)
    games = load_games(SPLITS["train"] + SPLITS["validation"], RAW_DIR)
    print(f"Idea: {args.idea} (other ideas in use: {', '.join(others) or 'none'})")
    print("MAE on the validation season, all players (lower is better)")
    for name in MODELS:
        rows = {}
        for label, ideas in {"without": others, "with": (*others, args.idea)}.items():
            predicted = train_and_predict(games, name, SPLITS["train"], ideas)
            results, _ = evaluate(games, predicted, SPLITS["validation"])
            rows[label] = results["All players"][1]["MAE"]
        rows["change"] = rows["with"] - rows["without"]
        print(f"\n{name}\n{pd.DataFrame(rows).T.round(4).to_string()}")


def run_predict(args: argparse.Namespace) -> None:
    games = load_games(ALL_SEASONS, RAW_DIR)
    player_id = find_player(games, args.player)
    last = games[games["player_id"] == player_id].iloc[-1]
    print(f"{last['player']} ({last['team']}), last played {last['tipoff']:%Y-%m-%d}")
    print("Next game, if he plays:")
    for target, value in predict_next_game(games, player_id).items():
        print(f"  {target:<9}{value:5.1f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nba-predictor")
    commands = parser.add_subparsers(required=True)

    download = commands.add_parser("download", help="download the data")
    download.add_argument("--force", action="store_true", help="ignore cached files")
    download.set_defaults(run=run_download)

    evaluation = commands.add_parser("evaluate", help="score the baseline")
    evaluation.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluation.set_defaults(run=run_evaluate)

    compare = commands.add_parser("compare", help="train the models and compare them")
    compare.set_defaults(run=run_compare)

    test_idea = commands.add_parser("test-idea", help="measure what one feature idea adds")
    test_idea.add_argument("idea", choices=list(IDEAS))
    test_idea.set_defaults(run=run_test_idea)

    predict = commands.add_parser("predict", help="predict a player's next game")
    predict.add_argument("player", help="for example 'Nikola Jokic'")
    predict.set_defaults(run=run_predict)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (FileNotFoundError, ValueError, requests.RequestException) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
