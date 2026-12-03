"""Opposition batter report: how a batter scores, how he gets out, and how to bowl to him.

Every comparison is against the LEAGUE average for the same situation (same bowler type,
same phase, same seasons), and every claim carries an evidence label based on sample size.
Numbers are "shrunk" toward the league average when the sample is small, so 3 balls of
leg-spin can never produce a headline.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from src.features.player_roles import load_roles
from src.ingest.parse import load_tables

K_BALLS = 40            # shrinkage strength (balls) for strike rate and dismissal rate
WICKET_RUNS = 20.0      # a wicket is worth ~20 runs to the bowling side in T20 (rule of thumb)
PHASES = [("Powerplay", 0, 5), ("Middle", 6, 14), ("Death", 15, 19)]


def evidence(balls: int) -> str:
    if balls >= 150:
        return "strong"
    if balls >= 50:
        return "fair"
    return "thin"


@lru_cache(maxsize=1)
def _deliveries() -> pd.DataFrame:
    """Batting-relevant balls (wides excluded) with bowler type and phase attached."""
    d = load_tables("ipl")["deliveries"]
    d = d[~d.is_super_over & (d.wides == 0)].copy()
    roles = load_roles().set_index("player")
    d["bowl_group"] = d.bowler.map(roles.bowl_group).fillna("unknown")
    d["bowl_type"] = d.bowler.map(roles.bowl_type).replace("", np.nan)
    d["bowl_type"] = d.bowl_type.fillna(d.bowl_group.map({"pace": "pace (type unknown)",
                                                         "spin": "spin (type unknown)"}))
    d["phase"] = pd.cut(d.over, [-1, 5, 14, 99], labels=[p[0] for p in PHASES]).astype(str)
    d["out"] = d.is_wicket & (d.player_out == d.batter)
    d["bowler_out"] = d.out & d.is_bowler_wicket
    d["is_dot"] = d.total_runs == 0
    d["boundary"] = d.runs_batter.isin([4, 6])
    # Ball number of the batter's innings (1 = first ball he faced)
    d["ball_no"] = d.groupby(["match_id", "innings", "batter"]).cumcount() + 1
    return d


def _agg(g: pd.core.groupby.DataFrameGroupBy) -> pd.DataFrame:
    a = g.agg(balls=("runs_batter", "size"), runs=("runs_batter", "sum"), outs=("bowler_out", "sum"),
              dots=("is_dot", "sum"), boundaries=("boundary", "sum"))
    a["sr"] = a.runs / a.balls * 100
    a["balls_per_out"] = a.balls / a.outs.replace(0, np.nan)
    a["dot_pct"] = a.dots / a.balls * 100
    return a


def _vs_league(mine: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """Attach league averages and shrunk estimates + an 'edge' for the bowling side (runs per 10 balls)."""
    m = mine.join(league[["sr", "balls", "outs"]].rename(columns={"sr": "lg_sr", "balls": "lg_balls",
                                                                 "outs": "lg_outs"}), how="left")
    lg_rpb = m.lg_sr / 100
    lg_wpb = m.lg_outs / m.lg_balls
    m["rpb_shrunk"] = (m.runs + K_BALLS * lg_rpb) / (m.balls + K_BALLS)
    m["wpb_shrunk"] = (m.outs + K_BALLS * lg_wpb) / (m.balls + K_BALLS)
    # Positive edge = good for the bowling side vs an average batter in the same matchup.
    m["bowler_edge"] = ((lg_rpb - m.rpb_shrunk) + WICKET_RUNS * (m.wpb_shrunk - lg_wpb)) * 10
    m["evidence"] = m.balls.map(evidence)
    return m


def batter_list(min_balls: int = 100, since: int = 2024) -> list[dict]:
    d = _deliveries()
    r = d[d.season_year >= since]
    g = r.groupby("batter").agg(balls=("runs_batter", "size"), runs=("runs_batter", "sum"),
                                last=("date", "max"))
    g = g[g.balls >= min_balls].sort_values("runs", ascending=False)
    teams = r.sort_values("date").groupby("batter").batting_team.last()
    return [{"name": n, "team": str(teams.get(n, "")), "runs": int(x.runs), "balls": int(x.balls)}
            for n, x in g.iterrows()]


def batter_report(name: str, since: int = 2024) -> dict:
    d = _deliveries()
    window = d[d.season_year >= since]
    me = window[window.batter == name]
    if me.empty:
        me_all = d[d.batter == name]
        if me_all.empty:
            raise KeyError(f"no data for batter '{name}'")
        since = int(me_all.season_year.min())
        window, me = d[d.season_year >= since], me_all[me_all.season_year >= since]

    roles = load_roles().set_index("player")
    hand = roles.bat_hand.get(name, "") if name in roles.index else ""
    innings = me.groupby(["match_id", "innings"]).ngroups
    outs_total = int(me.out.sum())
    total = {
        "innings": int(innings), "runs": int(me.runs_batter.sum()), "balls": int(len(me)),
        "outs": outs_total, "sr": round(me.runs_batter.sum() / len(me) * 100, 1),
        "average": round(me.runs_batter.sum() / outs_total, 1) if outs_total else None,
        "dot_pct": round(me.is_dot.mean() * 100, 1), "boundary_pct": round(me.boundary.mean() * 100, 1),
        "league_sr": round(window.runs_batter.sum() / len(window) * 100, 1),
    }

    # --- vs bowler type and vs group x phase -------------------------------
    by_type = _vs_league(_agg(me.groupby("bowl_type")), _agg(window.groupby("bowl_type")))
    grid = _vs_league(_agg(me.groupby(["bowl_group", "phase"])), _agg(window.groupby(["bowl_group", "phase"])))
    by_phase = _vs_league(_agg(me.groupby("phase")), _agg(window.groupby("phase")))

    # --- how he gets out ----------------------------------------------------
    w = me[me.out]
    dismissals = (w.groupby(["wicket_type", "bowl_group"]).size().rename("n").reset_index()
                  .sort_values("n", ascending=False))
    # Dismissal mode vs the league: share of HIS dismissals vs share of ALL dismissals.
    mode = {"caught": "caught", "caught and bowled": "caught", "bowled": "bowled/lbw", "lbw": "bowled/lbw",
            "stumped": "stumped", "run out": "run out"}
    mine_m = w.wicket_type.map(mode).value_counts(normalize=True)
    lg_m = window[window.out].wicket_type.map(mode).value_counts(normalize=True)
    dismissal_modes = [{"mode": m, "n": int((w.wicket_type.map(mode) == m).sum()),
                        "pct": round(float(mine_m.get(m, 0)) * 100, 1), "league_pct": round(float(lg_m.get(m, 0)) * 100, 1)}
                       for m in ["caught", "bowled/lbw", "stumped", "run out"]]

    # --- start of innings ----------------------------------------------------
    first10, after10 = me[me.ball_no <= 10], me[me.ball_no > 10]
    lg_first10 = window[window.ball_no <= 10]
    start = {
        "sr_first10": round(first10.runs_batter.mean() * 100, 1) if len(first10) else None,
        "sr_after10": round(after10.runs_batter.mean() * 100, 1) if len(after10) else None,
        "league_sr_first10": round(lg_first10.runs_batter.mean() * 100, 1),
        "out_within_10_pct": round((w.ball_no <= 10).mean() * 100, 1) if len(w) else None,
        "league_out_within_10_pct": round((window[window.out].ball_no <= 10).mean() * 100, 1),
    }

    # --- named bowlers -------------------------------------------------------
    h2h = _agg(me.groupby("bowler"))
    h2h = h2h[h2h.balls >= 12].sort_values(["outs", "sr"], ascending=[False, True])
    h2h["bowl_type"] = [roles.bowl_type.get(b, "") if b in roles.index else "" for b in h2h.index]

    report = {
        "name": name, "bat_hand": {"L": "Left-hand bat", "R": "Right-hand bat"}.get(hand, ""),
        "team": str(me.sort_values("date").batting_team.iloc[-1]),
        "seasons": f"{since}–{int(window.season_year.max())}", "total": total,
        "by_type": _records(by_type, "bowl_type"),
        "grid": _records(grid.reset_index(), None),
        "by_phase": _records(by_phase, "phase"),
        "dismissals": dismissals.to_dict("records"),
        "dismissal_modes": dismissal_modes,
        "start": start,
        "bowlers": _records(h2h.head(8), "bowler"),
    }
    report["plan"] = make_plan(report, grid, by_type, start, total)
    return report


def _records(df: pd.DataFrame, index_name: str | None) -> list[dict]:
    out = df.reset_index() if index_name else df
    if index_name and index_name not in out.columns:
        out = out.rename(columns={"index": index_name})
    cols = [c for c in out.columns if c not in ("dots",)]
    return [{k: (None if (isinstance(v, float) and np.isnan(v)) else
                 (round(v, 2) if isinstance(v, float) else (int(v) if isinstance(v, (np.integer,)) else v)))
             for k, v in r.items()} for r in out[cols].to_dict("records")]


def make_plan(rep: dict, grid: pd.DataFrame, by_type: pd.DataFrame, start: dict, total: dict) -> list[dict]:
    """Turn the numbers into a short bowling plan. Plain templates, no generated text."""
    plan = []
    g = grid[grid.balls >= 25].copy()
    g = g[[i[0] != "unknown" for i in g.index]]
    def reason(r: pd.Series, good_for_bowler: bool) -> str:
        """Quote the number that actually drives the advice: scoring rate, wicket rate, or both."""
        lg_bpo = r.lg_balls / r.lg_outs if r.lg_outs else np.nan
        bpo = r.balls_per_out
        slower, faster = r.sr < r.lg_sr - 3, r.sr > r.lg_sr + 3
        falls_more = not np.isnan(bpo) and bpo < lg_bpo * 0.85
        falls_less = np.isnan(bpo) or bpo > lg_bpo * 1.15
        sr_txt = f"strike rate {r.sr:.0f} (league {r.lg_sr:.0f})"
        out_txt = (f"out every {bpo:.0f} balls (league {lg_bpo:.0f})" if not np.isnan(bpo)
                   else f"not out once in {int(r.balls)} balls")
        if good_for_bowler:
            parts = ([sr_txt] if slower else []) + ([out_txt] if falls_more else [])
        else:
            parts = ([sr_txt] if faster else []) + ([out_txt] if falls_less else [])
        return ", ".join(parts) or f"{sr_txt}, {out_txt}"

    if len(g):
        best = g.sort_values("bowler_edge", ascending=False).iloc[0]
        grp, ph = best.name
        if best.bowler_edge > 0.3:
            plan.append({"kind": "attack", "evidence": best.evidence,
                         "text": f"Use {grp} in the {ph.lower()}: {reason(best, True)}."})
        worst = g.sort_values("bowler_edge").iloc[0]
        grp, ph = worst.name
        if worst.bowler_edge < -0.3:
            plan.append({"kind": "avoid", "evidence": worst.evidence,
                         "text": f"Avoid {grp} in the {ph.lower()}: {reason(worst, False)}."})

    t = by_type[(by_type.balls >= 30) & ~by_type.index.str.contains("unknown")]
    if len(t):
        bt = t.sort_values("bowler_edge", ascending=False).iloc[0]
        if bt.bowler_edge > 0.3:
            plan.append({"kind": "attack", "evidence": bt.evidence,
                         "text": f"Best bowler type: {bt.name} - {reason(bt, True)}, "
                                 f"{int(bt.outs)} dismissals in {int(bt.balls)} balls."})

    if start["sr_first10"] is not None and start["sr_after10"] is not None:
        slow = start["sr_first10"] < start["league_sr_first10"] - 8 and start["sr_after10"] > total["league_sr"]
        if slow:
            plan.append({"kind": "attack", "evidence": evidence(total["balls"] // 4),
                         "text": f"Attack him early: strike rate {start['sr_first10']:.0f} in his first 10 balls, "
                                 f"{start['sr_after10']:.0f} once set. Bring your best wicket-taker on as soon as he arrives."})
        elif start["sr_first10"] > start["league_sr_first10"] + 25:
            plan.append({"kind": "note", "evidence": evidence(total["balls"] // 4),
                         "text": f"Fast starter: {start['sr_first10']:.0f} strike rate in his first 10 balls. "
                                 f"Don't feed him width early; start with your most accurate bowler."})

    # Only mention a dismissal mode when it is clearly more common for him than for the league.
    advice = {"bowled/lbw": "attack the stumps", "stumped": "toss it up and beat him in the air",
              "caught": "he takes the aerial route - keep the boundary riders back",
              "run out": "squeeze the singles and attack the non-striker's end"}
    for m in rep["dismissal_modes"]:
        if m["n"] >= 4 and m["pct"] >= m["league_pct"] * 1.4 and m["mode"] != "caught":
            plan.append({"kind": "attack", "evidence": "fair" if m["n"] >= 6 else "thin",
                         "text": f"{m['mode'].capitalize()} is {m['pct']:.0f}% of his dismissals "
                                 f"(league {m['league_pct']:.0f}%) - {advice[m['mode']]}."})
    if not plan:
        plan.append({"kind": "note", "evidence": "thin",
                     "text": "No clear weakness in this period - bowl to your field and your strengths."})
    return plan
