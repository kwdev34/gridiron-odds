"""
NFL game winner predictor

Setup:  pip install pandas scikit-learn pyarrow
Run:    python nfl_predictor.py

Downloads free game data from nflverse, builds features using only earlier
games, checks which features help across ten past seasons, tests the winner
on seasons it never trained on, then predicts the upcoming games.
The first run downloads about 560 MB of stats, so it takes longer.
Injury statuses are usually final the Friday before a Sunday game, so run it
again close to kickoff.
"""
from collections import defaultdict, deque
from math import exp
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
STATS_URL = "https://github.com/nflverse/nflverse-data/releases/download"
CACHE = Path("nfl_data")   # downloaded stats are kept here

FIRST_SEASON = 2002   # first season used for training (earlier ones warm up Elo)
CHECK_SEASONS = range(2015, 2025)   # used to choose features and model
TEST_START = 2025     # this season onward is only used for the final test

K = 20                # how fast Elo ratings react to results
HOME_ELO = 48         # home advantage, in Elo points
FORM_GAMES = 5        # how many recent games count as "form"

EPA_MEMORY = 0.92     # per game: closer to 1 means older games count more
QB_MEMORY = 0.95
EPA_PRIOR_PLAYS = 150  # pulls small samples toward average
QB_PRIOR_PLAYS = 200
NEW_QB_RATING = -0.05  # unproven quarterbacks start a little below average

BASE = ["elo_diff", "margin_form_diff", "scoring_form_diff",
        "rest_diff", "home_field", "div_game"]
QB = ["qb_diff", "qb_change_diff"]
EPA = ["off_epa_diff", "def_epa_diff"]
COACH = ["fourth_diff", "two_diff", "onside_diff"]
INJURY = ["off_out_diff", "def_out_diff"]
SITUATION_EXTRAS = ["recent_home_edge", "bye_diff", "short_week_diff",
                    "time_zones", "night_game", "dome_team_in_cold",
                    "new_surface", "record_diff", "last_meeting"]
HABITS = ["turnover_diff", "penalty_diff", "big_play_diff", "sack_diff"]
REFEREE = ["referee_home_lean"]
LINE = ["spread_line"]     # points the home team is favored by

PREVIOUS = BASE + QB + COACH + INJURY
FEATURE_SETS = {
    "Previous version": PREVIOUS,
    "+ situation": PREVIOUS + SITUATION_EXTRAS,
    "+ team habits": PREVIOUS + HABITS,
    "+ referee": PREVIOUS + REFEREE,
    "+ everything": PREVIOUS + SITUATION_EXTRAS + HABITS + REFEREE + EPA,
}

# Hours behind Eastern time. Everyone not listed is on Eastern time.
TIME_ZONE = {**dict.fromkeys(["CHI", "DAL", "GB", "HOU", "KC", "MIN", "NO",
                              "TEN"], 1),
             **dict.fromkeys(["ARI", "DEN"], 2),
             **dict.fromkeys(["LA", "LAC", "LV", "SEA", "SF"], 3)}

# Coach risk: how many average decisions to mix in, so a few plays can't
# label a coach. COACH_MEMORY favors recent games.
COACH_PRIOR = {"fourth": 60, "two": 40, "onside": 80}
COACH_MEMORY = 0.97
SITUATION = ["yardline_100", "ydstogo", "margin", "game_seconds_remaining",
             "half_seconds_remaining", "qtr"]
FIRST_SNAPS = 2013    # snap counts, needed to weigh injuries, start here

# Teams that moved keep one name, so their history carries over
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def load_games():
    games = pd.read_csv(DATA_URL)
    games["home_team"] = games["home_team"].replace(MOVED)
    games["away_team"] = games["away_team"].replace(MOVED)
    games["gameday"] = pd.to_datetime(games["gameday"])
    return games.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def average(values):
    return sum(values) / len(values) if values else 0.0


def load_stats(folder, name, refresh, columns=None):
    """Download one stats file, reusing the saved copy of finished seasons."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}.parquet"
    if refresh or not path.exists():
        part = path.with_suffix(".part")   # avoids keeping a half download
        urlretrieve(f"{STATS_URL}/{folder}/{name}.parquet", part)
        part.replace(path)
    return pd.read_parquet(path, columns=columns)


def played_seasons(games):
    return sorted(games.loc[games["result"].notna(), "season"].unique())


def load_epa(games):
    """EPA totals and play counts per game, for each team and quarterback."""
    numbers = ["passing_epa", "rushing_epa", "attempts",
               "sacks_suffered", "carries"]
    teams, qbs = {}, defaultdict(list)
    seasons = played_seasons(games)
    for season in seasons:
        refresh = season == seasons[-1]
        t = load_stats("stats_team", f"stats_team_week_{season}", refresh,
                       ["season", "week", "team"] + numbers)
        p = load_stats("stats_player", f"stats_player_week_{season}", refresh,
                       ["season", "week", "team", "player_id", "position"]
                       + numbers)
        p = p[p["position"] == "QB"]
        for frame in (t, p):
            frame[numbers] = frame[numbers].fillna(0)
            frame["epa"] = frame["passing_epa"] + frame["rushing_epa"]
            frame["plays"] = (frame["attempts"] + frame["sacks_suffered"]
                              + frame["carries"])
            frame["team"] = frame["team"].replace(MOVED)
        for r in t.itertuples():
            teams[r.season, r.week, r.team] = (r.epa, r.plays)
        for r in p.itertuples():
            qbs[r.season, r.week, r.team].append((r.player_id, r.epa, r.plays))
    return teams, qbs


def load_box_scores(games):
    """Per-game turnovers, penalties, sacks, big plays and yards per play."""
    seasons = played_seasons(games)
    columns = ["season", "week", "team", "attempts", "carries",
               "passing_yards", "sacks_suffered",
               "sack_yards_lost", "passing_interceptions", "fumbles_lost_total",
               "penalty_yards", "passing_20", "rushing_20"]
    t = pd.concat([load_stats("stats_team", f"stats_team_week_{s}",
                              s == seasons[-1], columns) for s in seasons])
    t["team"] = t["team"].replace(MOVED)
    t = t.dropna(subset=["team"]).fillna(0)
    dropbacks = (t["attempts"] + t["sacks_suffered"]).clip(lower=1)
    t["turnovers"] = t["passing_interceptions"] + t["fumbles_lost_total"]
    t["big_plays"] = t["passing_20"] + t["rushing_20"]
    t["pass_yards_per_play"] = (
        t["passing_yards"] - t["sack_yards_lost"].abs()) / dropbacks
    return t.set_index(["season", "week", "team"]).to_dict("index")


def show_win_factors(games, box):
    """During a game, how often does the team that wins each battle win?"""
    battles = {  # name: (statistic, True if more is better)
        "Fewer turnovers": ("turnovers", False),
        "Better passing (yards per play)": ("pass_yards_per_play", True),
        "Fewer sacks taken": ("sacks_suffered", False),
        "More plays of 20+ yards": ("big_plays", True),
        "Fewer penalty yards": ("penalty_yards", False),
    }
    wins, counts = defaultdict(int), defaultdict(int)
    done = games[games["result"].notna() & (games["result"] != 0)
                 & (games["season"] >= FIRST_SEASON)]
    for g in done.itertuples():
        home = box.get((g.season, g.week, g.home_team))
        away = box.get((g.season, g.week, g.away_team))
        if not home or not away:
            continue
        for name, (stat, more_is_better) in battles.items():
            if home[stat] != away[stat]:
                home_better = (home[stat] > away[stat]) == more_is_better
                counts[name] += 1
                wins[name] += home_better == (g.result > 0)
    print("\nDuring games: how often the team that did this won")
    for name in sorted(counts, key=lambda n: -wins[n] / counts[n]):
        print(f"  {name:<33} {wins[name] / counts[name]:.0%}")


def coach_decisions(season, refresh):
    """Every 4th down, touchdown try and kickoff, marked risky or safe."""
    p = load_stats("pbp", f"play_by_play_{season}", refresh, [
        "season", "week", "play_type", "down", "ydstogo", "yardline_100",
        "score_differential", "game_seconds_remaining",
        "half_seconds_remaining", "qtr", "posteam", "defteam", "wp",
        "two_point_attempt", "extra_point_attempt", "kickoff_attempt", "desc"])
    p["margin"], p["team"] = p["score_differential"], p["posteam"]

    # 4th downs while the game is still in doubt: going for it is risky
    fourth = p[(p["down"] == 4) & p["wp"].between(0.05, 0.95)
               & (p["two_point_attempt"] != 1)
               & p["play_type"].isin(["run", "pass", "punt", "field_goal"])]
    fourth = fourth.assign(
        kind="fourth", risky=fourth["play_type"].isin(["run", "pass"]))

    # After touchdowns: going for two is risky
    two = p[(p["two_point_attempt"] == 1) | (p["extra_point_attempt"] == 1)]
    two = two.assign(kind="two", risky=two["two_point_attempt"] == 1,
                     ydstogo=0, yardline_100=0)

    # Kickoffs: the data lists the receiving team first, so flip it
    kick = p[p["kickoff_attempt"] == 1]
    kick = kick.assign(
        kind="onside", team=kick["defteam"], margin=-kick["margin"],
        risky=kick["desc"].str.contains("onside", case=False, na=False),
        ydstogo=0, yardline_100=0)

    d = pd.concat([fourth, two, kick])
    d["risky"] = d["risky"].astype(int)
    d["team"] = d["team"].replace(MOVED)
    return d[["season", "week", "team", "kind", "risky"] + SITUATION]


def load_coach_risk(games):
    """Risks taken beyond what an average coach does in the same situation.
    "Average" comes from the three seasons before, so it uses no future data."""
    seasons = played_seasons(games)
    plays = pd.concat([coach_decisions(s, s == seasons[-1]) for s in seasons],
                      ignore_index=True)
    risk = defaultdict(dict)
    for kind, d in plays.groupby("kind"):
        for season in seasons:
            if season < FIRST_SEASON:   # too early to have three prior seasons
                past = d[d["season"] < FIRST_SEASON]
            else:
                past = d[d["season"].between(season - 3, season - 1)]
            now = d[d["season"] == season]
            typical = HistGradientBoostingClassifier(
                learning_rate=0.08, max_iter=80, max_leaf_nodes=12,
                min_samples_leaf=40, random_state=0)
            typical.fit(past[SITUATION], past["risky"])
            extra = now["risky"] - typical.predict_proba(now[SITUATION])[:, 1]
            for (week, team), e in extra.groupby([now["week"], now["team"]]):
                risk[season, week, team][kind] = (e.sum(), len(e))
    return risk


def load_injuries(games):
    """Players ruled out or doubtful, and each player's share of snaps.
    Quarterbacks are skipped because they have their own rating."""
    seasons = [s for s in played_seasons(games) if s >= FIRST_SNAPS]
    ids = load_stats("players", "players", True, ["gsis_id", "pfr_id"])
    ids = ids.dropna().drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"]
    outs, snaps = defaultdict(set), {}
    for season in seasons:
        refresh = season == seasons[-1]
        s = load_stats("snap_counts", f"snap_counts_{season}", refresh)
        s["id"] = s["pfr_player_id"].map(ids)
        s = s[s["id"].notna() & (s["position"] != "QB")].copy()
        s["team"] = s["team"].replace(MOVED)
        shares = ["offense_pct", "defense_pct"]
        s[shares] = s[shares].fillna(0)
        for (week, team), g in s.groupby(["week", "team"]):
            snaps[season, week, team] = {
                p: (o, d) for p, o, d in zip(g["id"], *(g[c] for c in shares))}

        hurt = load_stats("injuries", f"injuries_{season}", refresh)
        hurt = hurt[hurt["report_status"].isin(["Out", "Doubtful"])]
        for h in hurt.itertuples():
            team = MOVED.get(h.team, h.team)
            outs[int(h.season), int(h.week), team].add(h.gsis_id)
    return outs, snaps


class Rating:
    """EPA per play that favors recent games and distrusts small samples."""

    def __init__(self, memory, prior_plays, prior=0.0):
        self.memory, self.prior_plays, self.prior = memory, prior_plays, prior
        self.epa = self.plays = 0.0

    def add(self, epa, plays):
        self.epa = self.epa * self.memory + epa
        self.plays = self.plays * self.memory + plays

    @property
    def value(self):
        return ((self.epa + self.prior * self.prior_plays)
                / (self.plays + self.prior_plays))


def add_features(games, team_epa, qb_epa, risk, outs, snaps, box):
    """Walk through games in date order. Record what we knew BEFORE each game,
    and only then update the ratings with its result. This prevents leakage."""
    elo = defaultdict(lambda: 1500.0)
    margins = defaultdict(lambda: deque(maxlen=FORM_GAMES))
    points = defaultdict(lambda: deque(maxlen=FORM_GAMES))
    offense = defaultdict(lambda: Rating(EPA_MEMORY, EPA_PRIOR_PLAYS))
    defense = defaultdict(lambda: Rating(EPA_MEMORY, EPA_PRIOR_PLAYS))
    qbs = defaultdict(lambda: Rating(QB_MEMORY, QB_PRIOR_PLAYS, NEW_QB_RATING))
    usual_qb = {}   # rating of the quarterback play each team is used to
    last_qb = {}    # used when the next starter isn't listed yet
    coaches = defaultdict(lambda: {
        kind: Rating(COACH_MEMORY, prior) for kind, prior in COACH_PRIOR.items()})
    snap_share = defaultdict(dict)   # each player's usual share of snaps
    habits = {h: defaultdict(lambda: deque(maxlen=8)) for h in HABITS}
    record = defaultdict(list)       # results this season
    last_meeting = {}
    usual_surface = {}
    home_edge = deque(maxlen=400)    # home wins beyond what Elo expected
    referees = defaultdict(lambda: Rating(1.0, 100))
    season = None
    rows = []

    for g in games.itertuples():
        if g.season != season:  # new season: pull ratings a third back to average
            season = g.season
            record.clear()
            for team in elo:
                elo[team] = 1500 + (elo[team] - 1500) * 2 / 3
            for rating in [*offense.values(), *defense.values()]:
                rating.epa *= 2 / 3

        home, away = g.home_team, g.away_team
        home_field = 0 if g.location == "Neutral" else 1
        elo_diff = elo[home] - elo[away]

        starter = {}
        for team, qb in ((home, g.home_qb_id), (away, g.away_qb_id)):
            starter[team] = last_qb.get(team) if pd.isna(qb) else qb
        qb_now = {t: qbs[starter[t]].value for t in (home, away)}
        # Positive means better than the team's usual, negative means a backup
        qb_change = {t: qb_now[t] - usual_qb.get(t, qb_now[t])
                     for t in (home, away)}

        home_risk = {k: v.value for k, v in coaches[g.home_coach].items()}
        away_risk = {k: v.value for k, v in coaches[g.away_coach].items()}

        # Add up the usual snaps of missing players, on offense and defense
        lost = {}
        for team in (home, away):
            missing = [snap_share[team].get(p, (0, 0))
                       for p in outs.get((g.season, g.week, team), ())]
            lost[team] = [sum(m[side] for m in missing) for side in (0, 1)]

        edge = average(home_edge)
        outdoors = g.roof in ("outdoors", "open")
        surface = "grass" if "grass" in str(g.surface) else "turf"
        cold = outdoors and g.gameday.month in (12, 1, 2)
        zones = abs(TIME_ZONE.get(home, 0) - TIME_ZONE.get(away, 0))
        indoor_team = usual_surface.get(away, ("", False))[1]
        away_surface = usual_surface.get(away, (surface, False))[0]
        met = last_meeting.get(frozenset((home, away)), {})

        rows.append({
            "recent_home_edge": edge * home_field,
            "bye_diff": (g.home_rest >= 12) * 1 - (g.away_rest >= 12) * 1,
            "short_week_diff": (g.home_rest <= 5) * 1 - (g.away_rest <= 5) * 1,
            "time_zones": zones * home_field,
            "night_game": home_field * (str(g.gametime) >= "19:00"
                                        and pd.notna(g.gametime)),
            "dome_team_in_cold": int(cold and indoor_team),
            "new_surface": home_field * (away_surface != surface),
            "record_diff": average(record[home]) - average(record[away]),
            "last_meeting": met.get(home, 0) - met.get(away, 0),
            **{h: average(habits[h][home]) - average(habits[h][away])
               for h in HABITS},
            "referee_home_lean": 0.0 if pd.isna(g.referee)
            else referees[g.referee].value * home_field,
            "elo_diff": elo_diff,
            "margin_form_diff": average(margins[home]) - average(margins[away]),
            "scoring_form_diff": average(points[home]) - average(points[away]),
            "rest_diff": g.home_rest - g.away_rest,
            "home_field": home_field,
            "qb_diff": qb_now[home] - qb_now[away],
            "qb_change_diff": qb_change[home] - qb_change[away],
            "off_epa_diff": offense[home].value - offense[away].value,
            # EPA allowed: lower is better, so flip it to keep "higher is better"
            "def_epa_diff": defense[away].value - defense[home].value,
            **{f"{k}_diff": home_risk[k] - away_risk[k] for k in COACH_PRIOR},
            "off_out_diff": lost[home][0] - lost[away][0],
            "def_out_diff": lost[home][1] - lost[away][1],
        })

        if pd.isna(g.result):   # not played yet, so nothing to learn from
            continue

        # result = home score minus away score
        expected = 1 / (1 + 10 ** (-(elo_diff + HOME_ELO * home_field) / 400))
        actual = 1.0 if g.result > 0 else 0.0 if g.result < 0 else 0.5
        # Bigger wins count more, up to a point
        size = (abs(g.result) + 1) ** 0.5 / 2.5
        change = K * size * (actual - expected)

        if home_field:
            neutral = 1 / (1 + 10 ** (-elo_diff / 400))
            home_edge.append(actual - neutral)
            if pd.notna(g.referee):
                # Home wins beyond both Elo and the league-wide home edge
                referees[g.referee].add(actual - neutral - edge, 1)
            usual_surface[home] = (surface, g.roof in ("dome", "closed"))
        record[home].append(actual)
        record[away].append(1 - actual)
        last_meeting[frozenset((home, away))] = {home: g.result / 2,
                                                 away: -g.result / 2}
        home_box = box.get((g.season, g.week, home))
        away_box = box.get((g.season, g.week, away))
        if home_box and away_box:
            for team, own, other in ((home, home_box, away_box),
                                     (away, away_box, home_box)):
                for habit, stat, sign in (
                        ("turnover_diff", "turnovers", -1),
                        ("penalty_diff", "penalty_yards", -1),
                        ("big_play_diff", "big_plays", 1),
                        ("sack_diff", "sacks_suffered", -1)):
                    habits[habit][team].append(sign * (own[stat] - other[stat]))
        elo[home] += change
        elo[away] -= change
        margins[home].append(g.result)
        margins[away].append(-g.result)
        points[home].append(g.home_score)
        points[away].append(g.away_score)

        for team, opponent in ((home, away), (away, home)):
            key = (g.season, g.week, team)
            if key in team_epa:
                offense[team].add(*team_epa[key])
                defense[opponent].add(*team_epa[key])
            usual_qb[team] = (0.8 * usual_qb.get(team, qb_now[team])
                              + 0.2 * qb_now[team])
            last_qb[team] = starter[team]
            for qb, epa, plays in qb_epa.get(key, []):
                qbs[qb].add(epa, plays)

            coach = g.home_coach if team == home else g.away_coach
            for kind in COACH_PRIOR:
                coaches[coach][kind].add(*risk.get(key, {}).get(kind, (0, 0)))

            if key in snaps:
                usual, latest = snap_share[team], snaps[key]
                snap_share[team] = {
                    p: tuple(0.65 * a + 0.35 * b for a, b in
                             zip(usual.get(p, (0, 0)), latest.get(p, (0, 0))))
                    for p in usual.keys() | latest.keys()}

    games = pd.concat([games, pd.DataFrame(rows, index=games.index)], axis=1)
    return games, coaches


def show_pregame_factors(played, features):
    """Effect of each factor with the others held equal. "Typical edge" is one
    standard deviation, starting from an even game."""
    model = make_models()["Logistic regression"]
    model.fit(played[features], played["home_win"])
    effects = pd.Series(model[-1].coef_[0], index=features)
    change = 1 / (1 + (-effects).apply(exp)) - 0.5
    print("\nBefore games: win chance change from a typical edge")
    for name in change.abs().sort_values(ascending=False).index:
        print(f"  {name:<20} {change[name] * 100:+5.1f} points"
              f"   (correlation with winning"
              f" {played[name].corr(played['home_win']):+.2f})")


def show_referees(played):
    """Do home teams beat expectations under some referees, and does it last?"""
    seen = played[played["referee"].notna() & (played["location"] == "Home")]
    seen = seen.assign(extra=seen["home_win"] - seen["expected"])
    overall = seen["extra"].mean()
    even = seen["season"] % 2 == 0
    a = seen[even].groupby("referee")["extra"].agg(["mean", "size"])
    b = seen[~even].groupby("referee")["extra"].agg(["mean", "size"])
    both = a.join(b, lsuffix="_even", rsuffix="_odd", how="inner")
    both = both[(both["size_even"] >= 40) & (both["size_odd"] >= 40)]
    print(f"\nReferee check ({len(both)} referees)")
    print("  Home lean in even seasons vs odd seasons: correlation "
          f"{both['mean_even'].corr(both['mean_odd']):+.2f}"
          "  (near 0 = luck, near 1 = real bias)")
    refs = seen.groupby("referee").agg(
        extra=("extra", "mean"), games=("extra", "size"),
        last=("season", "max"))
    refs = refs[(refs["games"] >= 80) & (refs["last"] == seen["season"].max())]
    refs = refs.sort_values("extra")
    for label, group in (("Most away-friendly results", refs.head(3)),
                         ("Most home-friendly results", refs.tail(3)[::-1])):
        print(f"  {label}: " + ", ".join(
            f"{r.Index} {(r.extra - overall) * 100:+.0f} pts ({r.games} games)"
            for r in group.itertuples()))


def show_coaches(games, coaches):
    """Rank current coaches by how often they go for it beyond what's typical."""
    now = games[(games["season"] == games["season"].max())
                & games["result"].notna()]
    current = {}
    for g in now.itertuples():
        current[g.home_team], current[g.away_team] = g.home_coach, g.away_coach
    ranked = sorted(set(current.values()), reverse=True,
                    key=lambda c: coaches[c]["fourth"].value)
    print("\nCoach risk on 4th down (vs an average coach in the same spots)")
    for label, group in (("Boldest", ranked[:5]), ("Safest", ranked[-5:][::-1])):
        print(f"  {label}: " + ", ".join(
            f"{c} {coaches[c]['fourth'].value * 100:+.1f}" for c in group))


def make_models():
    def logistic():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1))

    def boosting():
        return HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=120, max_leaf_nodes=6,
            min_samples_leaf=60, l2_regularization=5, random_state=0)

    return {
        "Logistic regression": logistic(),
        "Gradient boosting": boosting(),
        "Blend of both": VotingClassifier(
            [("logistic", logistic()), ("boosting", boosting())], voting="soft"),
    }


def report(name, truth, prob):
    print(f"  {name:<22} accuracy {accuracy_score(truth, prob > 0.5):.1%}"
          f"   log loss {log_loss(truth, prob):.4f}"
          f"   Brier {brier_score_loss(truth, prob):.3f}")


def implied(moneyline):
    """Turn American odds into a probability."""
    return (100 / (moneyline + 100)).where(
        moneyline > 0, -moneyline / (-moneyline + 100))


def past_seasons_check(played, features, model_name, seasons=CHECK_SEASONS):
    """Predict each check season using only the seasons before it."""
    probs = []
    for season in seasons:
        past = played[played["season"] < season]
        now = played[played["season"] == season]
        model = make_models()[model_name]
        model.fit(past[features], past["home_win"])
        probs.append(pd.Series(model.predict_proba(now[features])[:, 1],
                               index=now.index))
    return pd.concat(probs)


def main():
    games = load_games()
    print("Loading stats (slow the first time)...")
    risk = load_coach_risk(games)
    outs, snaps = load_injuries(games)
    box = load_box_scores(games)
    games, coaches = add_features(games, *load_epa(games), risk, outs, snaps, box)
    show_win_factors(games, box)
    show_coaches(games, coaches)

    # Finished games, without ties
    played = games[games["result"].notna() & (games["result"] != 0)
                   & (games["season"] >= FIRST_SEASON)].copy()
    played["home_win"] = (played["result"] > 0).astype(int)

    show_pregame_factors(played, FEATURE_SETS["+ everything"])
    played["expected"] = past_seasons_check(
        played, PREVIOUS, "Logistic regression",
        range(2006, played["season"].max() + 1))
    show_referees(played[played["expected"].notna()])

    # 1. Choose features and model on past seasons
    check = played[played["season"].isin(CHECK_SEASONS)]
    print(f"\nWhat helps? {CHECK_SEASONS[0]}-{CHECK_SEASONS[-1]} "
          f"({len(check)} games, lower log loss is better)")
    scores = {}
    for model_name in make_models():
        print(f" {model_name}")
        for set_name, features in FEATURE_SETS.items():
            prob = past_seasons_check(played, features, model_name)
            scores[model_name, set_name] = log_loss(check["home_win"], prob)
            report(set_name, check["home_win"], prob)
    best, best_set = min(scores, key=scores.get)
    features = FEATURE_SETS[best_set]
    print(f" Using: {best}, {best_set}")
    with_line = features + LINE
    prob = past_seasons_check(played, with_line, best)
    print(" Same model with the betting line added")
    report("+ betting line", check["home_win"], prob)

    # 2. Test on games it has never trained on
    before_test = played[played["season"] < TEST_START]
    model = make_models()[best]
    model.fit(before_test[features], before_test["home_win"])

    test = played[played["season"] >= TEST_START]
    test = test.dropna(subset=["home_moneyline", "away_moneyline"]).copy()
    test["prob"] = model.predict_proba(test[features])[:, 1]
    home, away = implied(test["home_moneyline"]), implied(test["away_moneyline"])
    test["market"] = home / (home + away)   # removes the bookmaker's cut

    print(f"\nTest on {TEST_START} onward ({len(test)} games)")
    print(f"  {'Always pick home':<22} accuracy {test['home_win'].mean():.1%}")
    report("This model", test["home_win"], test["prob"])
    line_model = make_models()[best]
    line_model.fit(before_test[with_line], before_test["home_win"])
    report("With betting line", test["home_win"],
           line_model.predict_proba(test[with_line])[:, 1])
    report("Betting market", test["home_win"], test["market"])

    # 3. When it says 70%, does it win about 70% of the time?
    confidence = test["prob"].where(test["prob"] > 0.5, 1 - test["prob"])
    correct = (test["prob"] > 0.5) == (test["home_win"] == 1)
    bands = pd.cut(confidence, [0.5, 0.6, 0.7, 0.8, 1.0])
    print("\nConfidence check")
    for band, hits in correct.groupby(bands, observed=True):
        print(f"  Said {band.left:.0%}-{band.right:.0%}: "
              f"right {hits.mean():.0%} of {len(hits)} games")

    # 4. Retrain on everything, then predict the next week
    model = make_models()[best]
    model.fit(played[features], played["home_win"])
    today = pd.Timestamp.now().normalize()
    upcoming = games[games["result"].isna() & (games["gameday"] >= today)].copy()
    if upcoming.empty:
        print("\nNo upcoming games on the schedule.")
        return
    first = upcoming.iloc[0]
    upcoming = upcoming[(upcoming["season"] == first["season"])
                        & (upcoming["week"] == first["week"])]
    upcoming["prob"] = model.predict_proba(upcoming[features])[:, 1]

    line_model = make_models()[best]
    line_model.fit(played[with_line], played["home_win"])
    has_line = upcoming["spread_line"].notna()
    upcoming["line_prob"] = float("nan")
    if has_line.any():
        upcoming.loc[has_line, "line_prob"] = line_model.predict_proba(
            upcoming.loc[has_line, with_line])[:, 1]

    print(f"\nPredictions: {first['season']} week {first['week']}")
    waiting = [t for t in [*upcoming["home_team"], *upcoming["away_team"]]
               if (first["season"], first["week"], t) not in outs]
    if waiting:
        print(f"  Note: no players ruled out yet for {len(waiting)} teams."
              " Rerun closer to kickoff.")
    for g in upcoming.itertuples():
        pick = g.home_team if g.prob > 0.5 else g.away_team
        line = "no line yet"
        if pd.notna(g.line_prob):
            line_pick = g.home_team if g.line_prob > 0.5 else g.away_team
            line = f"{line_pick:<3} {max(g.line_prob, 1 - g.line_prob):.0%}"
        print(f"  {g.gameday:%b %d}  {g.away_team:>3} at {g.home_team:<3}"
              f"  pick {pick:<3} {max(g.prob, 1 - g.prob):.0%}"
              f"   with line: {line}"
              f"   ({g.away_qb_name} vs {g.home_qb_name})")


if __name__ == "__main__":
    main()
