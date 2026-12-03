"""Leak-free player ratings: for every (match, player) the stats from matches BEFORE that match.

Why "before"? If a model sees a batter's 2026 numbers while predicting a 2026 match, it is
peeking at the future and the measured accuracy would be fake.

Shrinkage: players with little history are pulled toward a default (Bayesian average):
    rating = (player_total + K * default) / (player_count + K)
With K = 60 balls, a batter who faced 10 balls is ~85% default; one who faced 1,000 is ~6% default.
"""
import pandas as pd

# Defaults / shrinkage strengths (chosen once, not tuned on test data).
LG_BAT_RPB = 1.25      # league runs per ball faced (IPL ~ strike rate 125)
K_BAT_BALLS = 60
DEFAULT_RPM = 10.0     # runs per match for an unknown batter (between a tail-ender and a top-order bat)
K_BAT_MATCHES = 5
LG_BOWL_RPB = 1.33     # runs conceded per legal ball (~8.0 economy)
LG_BOWL_WPB = 0.050    # wickets per legal ball
K_BOWL_BALLS = 120
FRONTLINE_MIN_BALLS = 60  # bowled >= 10 overs before -> counts as a frontline bowler option


def per_match_stats(deliveries: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Batting and bowling totals per (match_id, player) for one match."""
    d = deliveries[~deliveries.is_super_over]

    bat = d.assign(faced=d.wides == 0).groupby(["match_id", "batter"], observed=True).agg(
        bat_runs=("runs_batter", "sum"), bat_balls=("faced", "sum")).reset_index()
    bat = bat.rename(columns={"batter": "player"})
    outs = d[d.is_wicket].groupby(["match_id", "player_out"]).size().rename("bat_outs").reset_index()
    outs = outs.rename(columns={"player_out": "player"})
    bat = bat.merge(outs, on=["match_id", "player"], how="outer").fillna(0)

    # Runs charged to the bowler exclude byes, leg-byes and penalties.
    conceded = d.total_runs - d.byes - d.legbyes - d.penalty
    bowl = d.assign(conceded=conceded, legal=d.is_legal).groupby(["match_id", "bowler"], observed=True).agg(
        bowl_runs=("conceded", "sum"), bowl_balls=("legal", "sum"), bowl_wkts=("is_bowler_wicket", "sum")
    ).reset_index().rename(columns={"bowler": "player"})
    return bat, bowl


def prior_player_ratings(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (match_id, player in XI) with ratings built ONLY from earlier matches."""
    m, players, d = tables["matches"], tables["players"], tables["deliveries"]
    bat, bowl = per_match_stats(d)

    df = players[["match_id", "team", "player"]].merge(m[["match_id", "date"]], on="match_id")
    df = df.merge(bat, on=["match_id", "player"], how="left").merge(bowl, on=["match_id", "player"], how="left")
    cols = ["bat_runs", "bat_balls", "bat_outs", "bowl_runs", "bowl_balls", "bowl_wkts"]
    df[cols] = df[cols].fillna(0)
    df["played"] = 1

    # Cumulative totals per player in date order, shifted by one match = "before this match".
    # Players are keyed by name within IPL; names are unique in the IPL registry.
    df = df.sort_values(["player", "date", "match_id"])
    prior = df.groupby("player")[cols + ["played"]].cumsum() - df[cols + ["played"]]
    prior.columns = [f"prior_{c}" for c in prior.columns]
    df = pd.concat([df[["match_id", "team", "player", "date"]], prior], axis=1)

    df["bat_rpb"] = (df.prior_bat_runs + K_BAT_BALLS * LG_BAT_RPB) / (df.prior_bat_balls + K_BAT_BALLS)
    df["bat_rpm"] = (df.prior_bat_runs + K_BAT_MATCHES * DEFAULT_RPM) / (df.prior_played + K_BAT_MATCHES)
    df["bowl_rpb"] = (df.prior_bowl_runs + K_BOWL_BALLS * LG_BOWL_RPB) / (df.prior_bowl_balls + K_BOWL_BALLS)
    df["bowl_wpb"] = (df.prior_bowl_wkts + K_BOWL_BALLS * LG_BOWL_WPB) / (df.prior_bowl_balls + K_BOWL_BALLS)
    df["is_frontline_bowler"] = df.prior_bowl_balls >= FRONTLINE_MIN_BALLS
    return df.reset_index(drop=True)
