"""Coach decision tools built on the Win Probability model.

These answer the questions a coach actually asks:
  * plan_next_overs : "How many runs do we need in the next N overs, and how many wickets can we lose?"
  * next_ball_impact: "What is a wicket / a dot / a boundary worth right now?"
  * safe_total      : "What first-innings total is enough at this ground?"
  * turning_points  : "Where did this match swing?"
  * make_state      : enter a live situation by hand (score, wickets, overs, target, venue)

Every number comes from our own trained models (no external AI).
"""
import numpy as np
import pandas as pd

from src.models.win_prob import load_states, match_win_curve, predict_bat_win, trainable

_TYPICAL: dict | None = None
_STATES: pd.DataFrame | None = None


def states() -> pd.DataFrame:
    global _STATES
    if _STATES is None:
        _STATES = load_states("ipl")
    return _STATES


# ---------------------------------------------------------------------------
# Changing a match state ("what if")
# ---------------------------------------------------------------------------
def shift_state(s: pd.Series, add_runs: int = 0, add_wkts: int = 0, add_balls: int = 0) -> pd.Series:
    """Return the state after `add_balls` more legal balls, `add_runs` runs and `add_wkts` wickets.

    Player-resource features are updated approximately:
      * bowling left shrinks in proportion to the balls used
      * each wicket removes one average batter from the "tank"
    """
    s = s.copy()
    max_balls = s.match_overs * 6
    add_wkts = int(min(add_wkts, 10 - s.wickets))
    old_typ = typical_resources(int(s.innings), int(s.wickets), int(s.balls_left))
    s["runs"] += add_runs
    s["wickets"] += add_wkts
    s["legal_balls"] = min(s.legal_balls + add_balls, max_balls)
    s["balls_left"] = max_balls - s.legal_balls
    s["crr"] = s.runs * 6 / s.legal_balls if s.legal_balls else 0.0
    if add_balls or add_wkts:
        # Move the player-resource features the way they move in REAL matches between these two
        # situations (e.g. captains save their best bowlers for the death), keeping this team's
        # own strength relative to typical.
        new_typ = typical_resources(int(s.innings), int(s.wickets), int(s.balls_left))
        for col in ("tank_runs", "bowl_exp_runs_left"):
            ratio = s[col] / old_typ[col] if old_typ[col] > 0 else 1.0
            s[col] = new_typ[col] * ratio
        s["tank_n"] = new_typ["tank_n"]
    s["runs_vs_par"] = s.runs - s.venue_par * s.legal_balls / max_balls
    s["proj_total"] = s.runs + s.bowl_exp_runs_left
    s["proj_vs_par"] = s.proj_total - s.venue_par
    if s.innings == 2:
        s["runs_needed"] = s.target - s.runs
        s["rrr"] = s.runs_needed * 6 / s.balls_left if s.balls_left > 0 else (0.0 if s.runs_needed <= 0 else 36.0)
        s["need_vs_par"] = s.runs_needed - s.venue_par * s.balls_left / max_balls
        s["need_vs_bowl"] = s.runs_needed - s.bowl_exp_runs_left
    return s


def win_pct(rows: list[pd.Series] | pd.DataFrame) -> np.ndarray:
    df = pd.DataFrame(rows) if isinstance(rows, list) else rows
    return predict_bat_win(df.reset_index(drop=True)) * 100


# ---------------------------------------------------------------------------
# Coach tools
# ---------------------------------------------------------------------------
def plan_next_overs(s: pd.Series, overs: int = 5, max_wkts: int = 3, run_step: int = 5) -> pd.DataFrame:
    """Win % for the BATTING team after the next `overs` overs, for each (runs scored, wickets lost).

    Rows = wickets lost, columns = runs scored. Read it like: "if we make 50 and lose 1, we're at 62%".
    """
    balls = min(overs * 6, int(s.balls_left))
    expected = s.bowl_exp_runs_left * balls / max(s.balls_left, 1)      # typical runs vs this attack
    hi = int(np.ceil(expected * 1.8 / run_step) * run_step) + run_step
    runs_grid = list(range(0, hi + 1, run_step))
    wkts_grid = list(range(0, min(max_wkts, 10 - int(s.wickets)) + 1))
    rows = [shift_state(s, r, w, balls) for w in wkts_grid for r in runs_grid]
    p = win_pct(rows).reshape(len(wkts_grid), len(runs_grid))
    return pd.DataFrame(p, index=pd.Index(wkts_grid, name="wickets_lost"),
                        columns=pd.Index(runs_grid, name="runs_scored"))


def plan_summary(plan: pd.DataFrame, s: pd.Series, overs: int, threshold: float = 50.0) -> list[str]:
    """Turn the planner grid into plain sentences: the minimum runs to stay above `threshold`%."""
    lines = []
    for w, row in plan.iterrows():
        ok = row[row >= threshold]
        if ok.empty:
            lines.append(f"Lose {w}: even {row.index.max()} runs keeps you below {threshold:.0f}%")
        else:
            lines.append(f"Lose {w} wicket{'s' if w != 1 else ''}: need {ok.index.min()}+ runs in next "
                         f"{overs} overs to stay at {threshold:.0f}%+")
    return lines


def next_ball_impact(s: pd.Series) -> pd.DataFrame:
    """Win % change (batting team) for each possible next-ball outcome."""
    base = win_pct([s])[0]
    outcomes = {"dot": (0, 0), "single": (1, 0), "four": (4, 0), "six": (6, 0), "wicket": (0, 1)}
    after = win_pct([shift_state(s, r, w, 1) for r, w in outcomes.values()])
    return pd.DataFrame({"outcome": list(outcomes), "win_pct_after": after.round(1),
                         "change": (after - base).round(1)})


def safe_total(venue: str | None = None, wickets: int = 6, totals=range(140, 261, 5)) -> pd.DataFrame:
    """P(team batting first wins) by final total, at a venue in the current era."""
    s = latest_context(venue)
    s["innings"] = 1
    rows = []
    for t in totals:
        r = s.copy()
        r["runs"], r["wickets"], r["legal_balls"], r["balls_left"] = t, wickets, 120, 0
        r["runs_vs_par"] = t - r.venue_par
        r["proj_vs_par"] = t - r.venue_par
        rows.append(r)
    return pd.DataFrame({"total": list(totals), "defend_win_pct": win_pct(rows).round(1)})


def turning_points(curve: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Biggest single-ball swings in a match, with a plain-English description."""
    c = curve.copy()
    c["swing"] = c.p_team1.diff() * 100
    c = c[c.ball_idx > 0]  # ignore the pre-innings rows
    top = c.reindex(c.swing.abs().sort_values(ascending=False).index).head(n)
    team1 = curve.batting_team.iloc[0]

    def describe(r):
        ov = f"{int(r.innings)}st inn" if r.innings == 1 else "2nd inn"
        at = f"{int(r.over)}.{int(r.legal_ball)}"
        if r.event_wicket:
            what = f"WICKET: {r.player_out} (b. {r.bowler})"
        elif r.event_runs >= 4:
            what = f"{int(r.event_runs)} by {r.batter} off {r.bowler}"
        else:
            what = f"{int(r.event_runs)} run(s), {r.batter} vs {r.bowler}"
        return f"{ov} {at}: {what}"

    top["description"] = top.apply(describe, axis=1)
    top["swing_for"] = np.where(top.swing > 0, team1, curve.bowling_team.iloc[0])
    return top[["innings", "over", "legal_ball", "description", "swing", "swing_for", "p_team1"]]


# ---------------------------------------------------------------------------
# Live situations entered by hand
# ---------------------------------------------------------------------------
def latest_context(venue: str | None = None) -> pd.Series:
    """Most recent match context (league par, venue par) for a venue, as a template state."""
    bs = states()
    known = bool(venue) and (bs.venue == venue).any()
    if known:
        return bs[bs.venue == venue].sort_values("date").iloc[-1].copy()
    # No / unknown ground -> an "average ground" at the current league par.
    row = bs.sort_values("date").iloc[-1].copy()
    row["venue"] = venue or "an average ground"
    row["venue_par"] = row.recent_par
    row["venue_effect"] = 0.0
    return row


RESOURCE_COLS = ["tank_runs", "tank_n", "tank_rpb", "bowl_exp_runs_left"]


def _typical_table() -> pd.DataFrame:
    """Median player-resource features by (innings, wickets, over) over the last 3 seasons."""
    global _TYPICAL
    if _TYPICAL is None:
        bs = trainable(states())
        recent = bs[bs.season_year >= bs.season_year.max() - 2].copy()
        recent["over_left"] = recent.balls_left // 6
        t = recent.groupby(["innings", "wickets", "over_left"])[RESOURCE_COLS].median()
        n = recent.groupby(["innings", "wickets", "over_left"]).size()
        _TYPICAL = t[n >= 20]  # only well-supported cells
    return _TYPICAL


def typical_resources(innings: int, wickets: int, balls_left: int) -> dict:
    """Typical player-resource features for a situation (used when XIs aren't entered and for 'what if').

    Falls back to the nearest well-supported (wickets, overs-left) cell.
    """
    t = _typical_table().loc[innings]
    idx = t.index.to_frame(index=False)

    def cell(over_left: int) -> pd.Series:
        dist = (idx.wickets - wickets).abs() * 3 + (idx.over_left - over_left).abs()
        return t.iloc[int(dist.values.argmin())]

    # Interpolate between whole overs so one ball never causes a jump.
    o = balls_left / 6
    lo = int(np.floor(o))
    w = o - lo
    return ((1 - w) * cell(lo) + w * cell(lo + 1)).to_dict()


def make_state(innings: int, runs: int, wickets: int, overs: float, target: int | None = None,
               venue: str | None = None) -> pd.Series:
    """Build a match state from a scoreboard, e.g. make_state(2, 120, 4, 14.2, target=190, venue=...).

    `overs` uses cricket notation: 14.2 = 14 overs and 2 balls.
    """
    s = latest_context(venue)
    legal = int(overs) * 6 + round((overs - int(overs)) * 10)
    if innings == 2:
        if target is None:
            raise ValueError("target is required in the 2nd innings")
        s["target"] = target
    s["innings"], s["match_overs"] = innings, 20
    s["runs"], s["wickets"], s["legal_balls"], s["balls_left"] = runs, wickets, legal, 120 - legal
    for k, v in typical_resources(innings, wickets, 120 - legal).items():
        s[k] = v
    return shift_state(s, 0, 0, 0)   # recompute every derived feature consistently


def latest_match_id() -> str:
    bs = states()
    return bs.sort_values("date").match_id.iloc[-1]


__all__ = ["plan_next_overs", "plan_summary", "next_ball_impact", "safe_total", "turning_points",
           "make_state", "match_win_curve", "states", "latest_match_id", "win_pct", "shift_state"]
