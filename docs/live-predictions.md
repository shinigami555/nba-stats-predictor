# Live predictions

Baseline predictions written down before tip-off. This is a fun check, not the evaluation: a few
games cannot show whether a model is accurate. See the README for scores on a full season.

"Typical miss" is the baseline's mean absolute error for that player in 2024-25 and in 2026-27 so
far. The 2025-26 test season is left out on purpose.

## Games on 25 December 2026 (US date)

| Player | Game | Stat | Predicted | Actual | Miss | Typical miss |
|---|---|---|---:|---:|---:|---:|
| LeBron James | PHI at LAL | Points | 20.1 | 24 | 3.9 | 6.2 |
| | | Rebounds | 5.9 | 12 | 6.1 | 2.8 |
| | | Assists | 6.2 | 6 | 0.2 | 2.3 |
| Nikola Jokic | DEN at GSW | Points | 21.7 | 22 | 0.3 | 7.4 |
| | | Rebounds | 8.7 | 14 | 5.3 | 3.7 |
| | | Assists | 8.7 | 14 | 5.3 | 2.9 |

The predictions were committed before tip-off, and the actual results were added afterwards.

Points were closer than usual for both players. Rebounds were too low for both, and so were Jokic's
assists. Two games are too few to explain why, so any reason is an idea to test on a full season.

## Game on 27 December 2026 (US date): my own prediction against the baseline and the model

Giannis Antetokounmpo, Hornets at Heat (129-123). My prediction and the baseline were committed before
tip-off, and mine was made before seeing the baseline's. The model's prediction was also made before
the game, but it was only added here afterwards, so the commit history cannot prove it.

The model is linear regression with the rebounding teammates feature.

| Stat | My range (middle) | Baseline | Model | Actual | My miss | Baseline miss | Model miss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Points | 25-30 (27.5) | 24.9 | 24.3 | 27 | **0.5** | 2.1 | 2.7 |
| Rebounds | 7-10 (8.5) | 11.6 | 11.3 | 10 | 1.5 | 1.6 | **1.3** |
| Assists | 5-7 (6.0) | 5.0 | 5.0 | 5 | 1.0 | **0.0** | **0.0** |

All three results were inside my ranges. My miss is measured from the middle of the range.

My reasons before the game, and what the box score shows:

- **Points:** he keeps driving into the paint and takes few three-pointers. *Partly right: 12 points in
  the paint and 10 free throws, but also 3 of 5 from three, more than his recent 2 attempts per game.*
- **Defenders:** the Hornets would rather play him one-on-one than let him pass. *Box scores cannot
  show this. Two of the three defenders I expected, Naz Reid and Moussa Diabate, did not play.*
- **Rebounds:** Bam Adebayo and Bobby Portis will take many of them, while he helps by boxing out.
  *Adebayo took 10 and Portis 4 in 12 minutes. Half of his own 10 were offensive rebounds.*
- **Assists:** he draws defenders and kicks the ball out, but his teammates will not score on every
  pass. *He had 5, at the low end of my range.*

One game cannot show which method is better.
