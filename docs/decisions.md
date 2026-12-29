# Key decisions

## 1. Data: SportsDataverse box score files

One file per season, no API key, and it includes the current season.

- `nba_api` (NBA.com) has more detail, but NBA.com limits request rates and does not answer many
  cloud servers. That makes automated runs fragile.
- Text commentary would have to be turned back into numbers that the box score already contains.
  It is useful for live predictions, and the same source publishes it as structured
  play-by-play data.

Trade-off: this depends on volunteers keeping the files updated, and the numbers are ESPN's.

## 2. Cleaning: what counts as a game

- **All-Star games are removed.** The source labels them as regular season games, so they are
  filtered by team id.
- **Games with 0 minutes are removed.** Some benched players are listed with 0 minutes and
  0 points. Keeping them would lower those players' averages. This also removes a few real
  appearances that lasted only seconds.
- **Playoff games are kept**, because they are real games that also need predictions.

Known gap: some Chicago Bulls rows in 2025-26 have no player id and are dropped. In seven Bulls
games the listed players' points therefore do not add up to the team score.

## 3. Split by time, never randomly

A random split would put a March game in training and a January game in testing, so the model would
be tested on the past while knowing the future. We train on older seasons and test on newer ones.

There are two later periods. We compare ideas on **validation**. If we also did that on the test
season, we would slowly pick whatever happens to suit it, and the final score would look too good.

## 4. No data leakage

Leakage means using information that was not available at prediction time.

- `shift(1)` in `rolling_average` makes sure that a game is not part of its own average.
- A test changes a game and all later ones, and checks that earlier predictions stay the same.
- Rotation players are chosen by their average minutes *before* the game, not by the minutes they
  went on to play.

During validation, history is still updated after every game. That is not leakage: before a game in
March, the results from February are known.

## 5. The baseline: average of the last 10 games

It is easy to explain and hard to beat by much. A complex model that does not beat it is not worth
having. 10 is a chosen number, not an optimised one: fewer games react faster but are noisier.

- Players with 1-9 earlier games use the games they have.
- History continues across seasons and team changes.

## 6. Metrics

- **MAE** is the main metric, because it is in points, rebounds or assists and easy to explain.
- **RMSE** punishes large misses more.
- **Bias** shows whether predictions are too high (positive) or too low (negative) on average.

Scores are shown for all players and for rotation players. Bench players who score 0-4 points are
easy to predict in absolute terms, so they make the overall error look smaller.

## 7. The first models

Linear regression, random forest and gradient boosting get the same features, the same training
seasons and the same validation season. Only the model differs, so the comparison is fair.

- The settings were chosen before looking at a validation score and have not been tuned.
- `predict` uses linear regression, which has the lowest points error so far, and shows the baseline
  next to it. The model is trained on the same three seasons as in the evaluation, so the reported
  error also describes the model that is really used.
- Before a game, the program cannot know who is injured. It starts from the squad of the team's latest
  game, and `--out` and `--back` correct it.
- The three models are very close. The final choice is made when the features are finished.

## 8. Features come from basketball ideas

Each idea is tested on its own: every model is trained without and with it, on the same games. An idea
is kept if it clearly lowers the validation error. See [experiments.md](experiments.md).

Facts about teammates use who was **available** before the game, not who ended up playing or for how
long, because that is only known afterwards.
