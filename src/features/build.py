"""Build the ball-state table: the match situation after every delivery (+ one row before ball 1).

Usage:
    python -m src.features.build --comp ipl

Output: data/processed/<comp>/ball_states.parquet

Every feature uses only information available at that moment in the match (plus player
ratings from earlier matches), so the models can be used live, ball by ball.
"""
import argparse
import math
from collections import deque

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import PROCESSED_DIR
from src.features.player_stats import LG_BOWL_RPB, LG_BOWL_WPB, prior_player_ratings
from src.ingest.parse import load_tables

RECENT_WINDOW = 18          # "last 3 overs" momentum window (legal balls)
PAR_WINDOW_MATCHES = 40     # recent league par score = mean 1st-innings total of last 40 matches
VENUE_K = 8                 # shrinkage strength for venue effect (in matches)
PART_TIMER_RPB = LG_BOWL_RPB + 0.25   # part-timers concede ~1.5 runs/ball more per over than average
PART_TIMER_WPB = LG_BOWL_WPB * 0.7


# ---------------------------------------------------------------------------
# Match-level context: league par score and venue par (leak-free)
# ---------------------------------------------------------------------------
def match_context(tables: dict) -> pd.DataFrame:
    m, inn = tables["matches"], tables["innings"]
    i2 = inn[(inn.innings == 2) & ~inn.is_super_over][["match_id", "target_overs", "target_runs"]]
    first = inn[(inn.innings == 1)][["match_id", "runs", "legal_balls"]].rename(
        columns={"runs": "first_inn_runs", "legal_balls": "first_inn_balls"})
    ctx = m.merge(i2, on="match_id", how="left").merge(first, on="match_id", how="left")
    ctx["match_overs"] = ctx.target_overs.fillna(ctx.overs_limit).astype(int)
    ctx = ctx.sort_values(["date", "match_id"]).reset_index(drop=True)

    # A first innings counts toward "par" only if it was a full, normal 20-over innings
    # (either all 120 balls used, or the team was bowled out).
    full = (ctx.match_overs == 20) & ctx.method.isna() & ctx.first_inn_runs.notna()
    runs_full = ctx.first_inn_runs.where(full)

    # Recent league par: mean of the previous N full first innings (shift(1) = exclude this match).
    ctx["recent_par"] = runs_full.shift(1).rolling(PAR_WINDOW_MATCHES, min_periods=10).mean()
    ctx["recent_par"] = ctx.recent_par.fillna(160.0)

    # Venue effect: how much above/below the recent par this ground has played, from earlier matches only.
    ctx["_resid"] = runs_full - ctx.recent_par
    grp = ctx.groupby("venue")["_resid"]
    prev_sum = grp.transform(lambda s: s.fillna(0).cumsum().shift(1).fillna(0))
    prev_n = grp.transform(lambda s: s.notna().astype(int).cumsum().shift(1).fillna(0))
    ctx["venue_effect"] = prev_sum / (prev_n + VENUE_K)
    ctx["venue_par"] = ctx.recent_par + ctx.venue_effect
    ctx["impact_era"] = (ctx.season_year >= 2023).astype(int)
    return ctx.drop(columns="_resid")


# ---------------------------------------------------------------------------
# Remaining bowling resource
# ---------------------------------------------------------------------------
def remaining_bowling(balls_left: int, options: list[tuple[float, float, int]]) -> tuple[float, float, int]:
    """Expected runs and wickets from the balls left, if the captain uses the cheapest bowlers first.

    options: list of (runs_per_ball, wickets_per_ball, quota_balls_left) for available bowlers.
    Balls not covered by frontline quotas are bowled by a part-timer.
    Returns (expected_runs, expected_wickets, frontline_balls_available).
    """
    exp_r = exp_w = 0.0
    need = balls_left
    frontline = 0
    for rpb, wpb, quota in sorted(options):
        if quota <= 0:
            continue
        frontline += quota
        use = min(quota, need)
        exp_r += use * rpb
        exp_w += use * wpb
        need -= use
    exp_r += need * PART_TIMER_RPB
    exp_w += need * PART_TIMER_WPB
    return exp_r, exp_w, min(frontline, balls_left)


# ---------------------------------------------------------------------------
# One innings -> list of state rows
# ---------------------------------------------------------------------------
def innings_states(dl: pd.DataFrame, ctx: pd.Series, bat_xi: pd.DataFrame, bowl_xi: pd.DataFrame,
                   target: float | None) -> list[dict]:
    max_balls = int(ctx.match_overs) * 6
    quota_balls = math.ceil(ctx.match_overs / 5) * 6        # 4 overs in a 20-over game

    bat_rpm = dict(zip(bat_xi.player, bat_xi.bat_rpm))
    bat_rpb = dict(zip(bat_xi.player, bat_xi.bat_rpb))
    fl = bowl_xi[bowl_xi.is_frontline_bowler]
    bowl_rating = {p: (r, w) for p, r, w in zip(bowl_xi.player, bowl_xi.bowl_rpb, bowl_xi.bowl_wpb)}
    frontline_pool = set(fl.player)

    runs = wkts = legal = 0
    recent = deque(maxlen=RECENT_WINDOW)   # (runs, wicket) per legal ball
    part_runs = part_balls = 0
    batted, out = set(), set()
    bat_runs, bat_balls = {}, {}
    bowl_balls = {}
    pair = []                              # the two not-out batters at the crease

    def snapshot(row_meta: dict) -> dict:
        balls_left = max_balls - legal
        yet = [p for p in bat_rpm if p not in batted and p not in out]
        tank = pair + yet
        tank_runs = sum(bat_rpm.get(p, 10.0) for p in tank)
        w = [bat_rpm.get(p, 10.0) for p in tank]
        tank_rpb = (np.average([bat_rpb.get(p, 1.25) for p in tank], weights=w) if tank else 1.0)
        pair_r = [bat_runs.get(p, 0) for p in pair]
        pair_b = [bat_balls.get(p, 0) for p in pair]

        options = []
        for p in frontline_pool | set(bowl_balls):
            r, wv = bowl_rating.get(p, (PART_TIMER_RPB, PART_TIMER_WPB))
            options.append((r, wv, quota_balls - bowl_balls.get(p, 0)))
        exp_r, exp_w, fl_balls = remaining_bowling(balls_left, options)

        s = {
            **row_meta,
            "runs": runs, "wickets": wkts, "legal_balls": legal, "balls_left": balls_left,
            "crr": runs * 6 / legal if legal else 0.0,
            "recent_runs": sum(r for r, _ in recent), "recent_wkts": sum(x for _, x in recent),
            "partnership_runs": part_runs, "partnership_balls": part_balls,
            "set_batter_balls": max(pair_b, default=0), "set_batter_runs": max(pair_r, default=0),
            "pair_rpm": sum(bat_rpm.get(p, 10.0) for p in pair),
            "tank_runs": tank_runs, "tank_rpb": tank_rpb, "tank_n": len(tank),
            "bowl_exp_runs_left": exp_r, "bowl_exp_wkts_left": exp_w, "frontline_balls_left": fl_balls,
        }
        if target is not None:
            need = target - runs
            s["target"] = target
            s["runs_needed"] = need
            s["rrr"] = need * 6 / balls_left if balls_left > 0 else (0.0 if need <= 0 else 36.0)
            s["rrr_minus_crr"] = s["rrr"] - s["crr"]
        return s

    meta0 = {"ball_idx": 0, "over": -1, "legal_ball": 0, "batter": None, "bowler": None,
             "event_runs": 0, "event_wicket": False, "player_out": None}
    states = [snapshot(meta0)]

    for i, d in enumerate(dl.itertuples(index=False), start=1):
        # Who is at the crease before this ball
        for p in (d.batter, d.non_striker):
            if p not in batted:
                batted.add(p)
                pair.append(p)
        runs += d.total_runs
        part_runs += d.total_runs
        if d.wides == 0:
            bat_runs[d.batter] = bat_runs.get(d.batter, 0) + d.runs_batter
            bat_balls[d.batter] = bat_balls.get(d.batter, 0) + 1
        if d.is_legal:
            legal += 1
            part_balls += 1
            bowl_balls[d.bowler] = bowl_balls.get(d.bowler, 0) + 1
            recent.append((d.total_runs, int(d.is_wicket)))
        if d.is_wicket:
            wkts += d.n_wickets
            out.add(d.player_out)
            pair = [p for p in pair if p != d.player_out]
            part_runs = part_balls = 0
        elif d.wicket_type in ("retired hurt", "retired not out"):
            pair = [p for p in pair if p != d.player_out]  # leaves the crease, may return later
            batted.discard(d.player_out)
        states.append(snapshot({
            "ball_idx": i, "over": d.over, "legal_ball": d.legal_ball, "batter": d.batter,
            "bowler": d.bowler, "event_runs": d.total_runs, "event_wicket": bool(d.is_wicket),
            "player_out": d.player_out,
        }))
    return states


# ---------------------------------------------------------------------------
def build_ball_states(comp: str) -> pd.DataFrame:
    t = load_tables(comp)
    ctx = match_context(t).set_index("match_id")
    ratings = prior_player_ratings(t)
    rat_by_match = {k: g for k, g in ratings.groupby("match_id")}
    d = t["deliveries"]
    d = d[~d.is_super_over]
    inn = t["innings"]
    targets = inn[(inn.innings == 2) & ~inn.is_super_over].set_index("match_id").target_runs

    rows = []
    for (mid, inn_no), dl in tqdm(d.groupby(["match_id", "innings"], sort=False), desc="ball states"):
        c = ctx.loc[mid]
        bat_team = dl.batting_team.iloc[0]
        r = rat_by_match[mid]
        bat_xi, bowl_xi = r[r.team == bat_team], r[r.team != bat_team]
        target = float(targets.get(mid)) if inn_no == 2 and pd.notna(targets.get(mid)) else None
        meta = {"match_id": mid, "innings": inn_no, "batting_team": bat_team,
                "bowling_team": dl.bowling_team.iloc[0]}
        for s in innings_states(dl, c, bat_xi, bowl_xi, target):
            s.update(meta)
            rows.append(s)

    bs = pd.DataFrame(rows)
    keep = ["date", "season_year", "venue", "match_overs", "recent_par", "venue_par", "venue_effect",
            "impact_era", "winner", "result", "method"]
    bs = bs.merge(ctx[keep], left_on="match_id", right_index=True)
    # Scale-free versions so the model transfers across eras (180 today ≈ 160 in 2010).
    bs["runs_vs_par"] = bs.runs - bs.venue_par * bs.legal_balls / (bs.match_overs * 6)
    if "runs_needed" in bs:
        bs["need_vs_par"] = bs.runs_needed - bs.venue_par * bs.balls_left / (bs.match_overs * 6)
    bs["phase"] = pd.cut(bs.legal_balls, [-1, 36, 90, 1000], labels=["powerplay", "middle", "death"])
    # Label: did the batting team win? (NaN for no result; ties handled at training time)
    bs["bat_team_won"] = np.where(bs.winner.isna(), np.nan, (bs.winner == bs.batting_team).astype(float))
    cols = ["match_id", "date", "season_year", "innings", "ball_idx"]
    return bs.sort_values(cols).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--comp", default="ipl")
    args = p.parse_args()
    bs = build_ball_states(args.comp)
    out = PROCESSED_DIR / args.comp / "ball_states.parquet"
    bs.to_parquet(out, index=False)
    print(f"saved {len(bs):,} ball states -> {out}")


if __name__ == "__main__":
    main()
