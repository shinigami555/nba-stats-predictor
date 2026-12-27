"""Machine learning models that predict points, rebounds and assists."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from nba_predictor.config import TARGETS
from nba_predictor.features import KEPT_IDEAS, build_features

# Each entry creates a new, untrained model. The settings are sensible starting values
# chosen before looking at any validation score; they have not been tuned.
MODELS = {
    "Linear regression": LinearRegression,
    # Every leaf averages at least 50 games, so single lucky nights are not memorised.
    "Random forest": lambda: RandomForestRegressor(
        n_estimators=200, min_samples_leaf=50, n_jobs=-1, random_state=0
    ),
    # Small learning steps, so that each new tree only corrects a little.
    "Gradient boosting": lambda: HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=150, min_samples_leaf=50, random_state=0
    ),
}


def train_and_predict(
    games: pd.DataFrame, name: str, train_seasons: list[int], ideas: tuple[str, ...] = KEPT_IDEAS
) -> pd.DataFrame:
    """Train on `train_seasons` only, then predict every game that has some history.

    A separate model is trained for points, rebounds and assists. A player's first game
    has no features, so its prediction is missing, exactly like the baseline.
    """
    features = build_features(games, ideas).dropna()
    train = features[games.loc[features.index, "season"].isin(train_seasons)]

    predictions = pd.DataFrame(index=games.index, columns=TARGETS, dtype=float)
    for target in TARGETS:
        model = MODELS[name]()
        model.fit(train, games.loc[train.index, target])
        predictions.loc[features.index, target] = model.predict(features)
    return predictions
