# Experiments

Each idea starts with a reason and a guess, made before seeing the result. The numbers are the change
in mean absolute error (MAE) on the 2024-25 season. Negative is better.

| Idea | Model | Points | Rebounds | Assists | Decision |
|---|---|---:|---:|---:|---|
| Playing style | Linear regression | +0.0024 | -0.0005 | +0.0001 | Set aside |
| | Random forest | -0.0092 | -0.0017 | +0.0006 | |
| | Gradient boosting | -0.0092 | -0.0010 | -0.0006 | |
| Rebounding teammates | Linear regression | -0.0598 | -0.0249 | -0.0114 | **Kept** |
| | Random forest | -0.0693 | -0.0338 | -0.0114 | |
| | Gradient boosting | -0.0660 | -0.0335 | -0.0125 | |

Both were tested on top of the player's own averages only.

## Playing style

- **Idea:** a player who drives into the paint scores differently from one who shoots threes.
- **Measured by:** share of shots that are threes, and free throws per shot, over his last 10 games.
- **Guess:** the error goes down in all three models.
- **Result:** a small gain for points in the two tree models, none in linear regression. Style probably
  matters only in combination with other things.
- **Decision:** set aside, and test again when more features are in.

## Rebounding teammates

- **Idea:** the more rebounds a player's teammates take, the fewer are left for him.
- **Measured by:** the last-10 rebound averages of the eight available teammates who usually play the
  most, added together.
- **Guess:** the rebounds error goes down the most, and points and assists hardly change.
- **Result:** all three errors go down in all three models. The effect on points was a surprise.
- **Likely reason:** the number drops when regular teammates are missing. In the fifth of the games
  where it was furthest below a player's normal level, he played 2.6 minutes more and scored 1.6 points
  more than his recent average. In the highest fifth it was 1.8 minutes and 1.0 points fewer.
- **Decision:** kept.
