"""Command line interface: download, evaluate, predict."""

import argparse
import sys

import requests

from nba_predictor.baseline import find_player, predict_next_game, predict_past_games
from nba_predictor.config import ALL_SEASONS, BASELINE_WINDOW, RAW_DIR, SPLITS
from nba_predictor.download import download_season
from nba_predictor.evaluate import evaluate
from nba_predictor.games import load_games


def run_download(args: argparse.Namespace) -> None:
    for season in ALL_SEASONS:
        path = download_season(season, RAW_DIR, force=args.force)
        print(f"{season - 1}-{season % 100}: {path}")


def run_evaluate(args: argparse.Namespace) -> None:
    seasons = SPLITS[args.split]
    history = [season for season in ALL_SEASONS if season <= max(seasons)]
    games = load_games(history, RAW_DIR)
    results, skipped = evaluate(games, predict_past_games(games), seasons)

    print(f"Baseline: average of the last {BASELINE_WINDOW} games, on the {args.split} split")
    for name, (count, scores) in results.items():
        print(f"\n{name}: {count:,} player-games\n{scores.round(2).to_string()}")
    print(f"\nSkipped {skipped} games by players with no earlier game")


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

    download = commands.add_parser("download", help="download box scores")
    download.add_argument("--force", action="store_true", help="ignore cached files")
    download.set_defaults(run=run_download)

    evaluation = commands.add_parser("evaluate", help="score the baseline")
    evaluation.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluation.set_defaults(run=run_evaluate)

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
