# Gridiron Odds

Predicts NFL game winners from free public data, using Elo ratings, quarterback form, coach risk-taking and injuries. It also shows how each factor relates to winning and compares itself honestly against the betting market.

## Results

Tested on 522 games from the 2025 and 2026 seasons (through week 16 of 2026). The model never trained on these games.

| | Accuracy | Log loss (lower is better) |
|---|---|---|
| Always pick the home team | 52.7% | |
| This model, stats only | 65.3% | 0.615 |
| This model, with the betting line | 66.1% | 0.605 |
| Betting market | 67.2% | 0.607 |

The model is roughly level with the market. It has not been shown to beat it. Several versions were compared on these same games during development, so treat the results as slightly optimistic.

## Quick start

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
python nfl_predictor.py
```

The first run downloads about 560 MB of stats into a folder called `nfl_data`. Later runs reuse it and only refresh the current season.

### Google Colab

1. Open a new notebook at https://colab.research.google.com
2. Paste the contents of `nfl_predictor.py` into a cell.
3. Press run.

Colab clears its files between sessions, so it downloads the stats again each time.

## What it prints

1. **During games:** how often the team that won each battle (turnovers, passing, sacks) won the game
2. **Coach risk:** the boldest and safest coaches on fourth down
3. **Before games:** how much a typical edge in each factor changes win chance
4. **Referee check:** whether any referee's home lean lasts from year to year
5. **What helps:** each set of factors tested on 2015-2024
6. **Test results:** accuracy on seasons the model never trained on
7. **Predictions:** the next week of games

A prediction looks like this:

```
Dec 31  BAL at CIN  pick CIN 62%   with line: CIN 76%   (Jacoby Brissett vs Joe Burrow)
```

The first number uses stats only. The second adds the betting line and tested better. The names are the listed starting quarterbacks, away team first.

**Run it close to kickoff.** Injury statuses and starters can change during the week.

## How it works

- Goes through every game since 1999 in date order and records only what was known before kickoff, so results never leak into predictions.
- Rates team strength with Elo, and quarterbacks by expected points added (EPA) per play.
- Compares each coach's fourth-down, two-point and onside kick choices with what is typical in the same situation.
- Weighs injuries by how much each missing player usually plays.
- Compares logistic regression, gradient boosting and a blend of both on past seasons, then uses the best one.

## Settings

These are at the top of `nfl_predictor.py`:

| Setting | What it does |
|---|---|
| `K` | How fast Elo ratings react to results |
| `HOME_ELO` | Size of home advantage, in Elo points |
| `FORM_GAMES` | How many recent games count as form |
| `TEST_START` | First season kept for the final test |
| `FEATURE_SETS` | Groups of factors to compare |

## Limits

- It can't see weather forecasts, players returning from injury, or teams resting starters.
- It doesn't adjust for a quarterback who is playing hurt.
- NFL games are noisy. A 75% pick still loses about 1 time in 4.

## Data

All data comes from [nflverse](https://github.com/nflverse). It is downloaded when you run the script and is not included here.

## Disclaimer

For education and entertainment. This is not betting advice. If gambling is a problem for you or someone you know in the US, call 1-800-GAMBLER.
