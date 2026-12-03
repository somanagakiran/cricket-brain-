"""Backend API for the Cricket Brain web app.

Run (from the project root):
    python -m src.api.server            # then open http://127.0.0.1:8000

Everything is computed locally by our own trained models. No external services are called.

Endpoints
    GET /api/meta                 venues, seasons, model summary
    GET /api/live                 live situation -> win %, next-ball value, next-overs plan
    GET /api/venue                safe-total curve for a ground
    GET /api/matches              list of matches (by season)
    GET /api/match/{id}           ball-by-ball win curve + turning points
    GET /api/batters              batters with enough recent data
    GET /api/batter/{name}        opposition batter report + bowling plan
    GET /api/model                accuracy + calibration on the unseen test season
"""
import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.coach import batter_report as br
from src.coach import win_tools as wt
from src.config import OUTPUTS_DIR, ROOT
from src.ingest.parse import load_tables

WEB_DIR = ROOT / "web"
app = FastAPI(title="Cricket Brain", version="0.3")


# ---------------------------------------------------------------------------
def clean(obj):
    """Make numpy / pandas values JSON-safe (NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) or math.isinf(obj) else round(float(obj), 3)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    return obj


@lru_cache(maxsize=1)
def matches_table() -> pd.DataFrame:
    return load_tables("ipl")["matches"]


def parse_overs(overs: float) -> int:
    whole = int(overs)
    balls = round((overs - whole) * 10)
    if balls > 5:
        raise HTTPException(400, "Overs use cricket notation: 14.2 means 14 overs and 2 balls (max .5).")
    return whole * 6 + balls


# ---------------------------------------------------------------------------
@app.get("/api/meta")
def meta():
    m = matches_table()
    venues = m[m.season_year >= 2022].venue.value_counts()
    model = json.loads((OUTPUTS_DIR / "win_prob" / "metrics.json").read_text())
    return clean({
        "venues": list(venues.index),
        "seasons": sorted(m.season_year.unique().tolist(), reverse=True),
        "latest_match": wt.latest_match_id(),
        "model": model["test_overall"]["final_model"],
        "test_season": model["split"]["test"],
    })


@app.get("/api/live")
def live(innings: int = Query(..., ge=1, le=2), runs: int = Query(..., ge=0, le=400),
         wickets: int = Query(..., ge=0, le=9), overs: float = Query(..., ge=0, le=19.5),
         target: int | None = Query(None, ge=1, le=400), venue: str | None = None,
         plan_overs: int = Query(3, ge=1, le=10)):
    legal = parse_overs(overs)
    if innings == 2 and not target:
        raise HTTPException(400, "A target is needed for the second innings.")
    if innings == 2 and runs >= target:
        raise HTTPException(400, "The batting side has already reached the target.")
    s = wt.make_state(innings, runs, wickets, overs, target, venue or None)
    now = float(wt.win_pct([s])[0])
    n_overs = max(1, min(plan_overs, (120 - legal) // 6))
    plan = wt.plan_next_overs(s, overs=n_overs)
    fine = wt.plan_next_overs(s, overs=n_overs, run_step=1)
    out = {
        "win_pct": now, "venue": s.venue, "venue_par": float(s.venue_par),
        "balls_left": int(s.balls_left), "crr": float(s.crr),
        "next_ball": wt.next_ball_impact(s).to_dict("records"),
        "plan": {"overs": n_overs, "runs": [int(c) for c in plan.columns],
                 "wickets": [int(i) for i in plan.index], "grid": plan.values.round(1).tolist()},
        "plan_lines": [],
    }
    # Minimum runs to stay level (50%) for each number of wickets lost.
    for w, row in fine.iterrows():
        ok = row[row >= 50]
        out["plan_lines"].append({"wickets": int(w), "runs": int(ok.index.min()) if len(ok) else None})
    if innings == 2:
        out.update(runs_needed=int(s.runs_needed), rrr=float(s.rrr))
    else:
        out.update(projected=float(s.runs + s.bowl_exp_runs_left))
    return clean(out)


@app.get("/api/venue")
def venue(venue: str | None = None, wickets: int = Query(6, ge=0, le=9)):
    t = wt.safe_total(venue or None, wickets=wickets, totals=range(130, 271, 5))
    ctx = wt.latest_context(venue or None)

    def first(level):
        hit = t[t.defend_win_pct >= level]
        return int(hit.total.iloc[0]) if len(hit) else None

    return clean({"venue": ctx.venue, "venue_par": float(ctx.venue_par), "league_par": float(ctx.recent_par),
                  "table": t.to_dict("records"), "par50": first(50), "safe70": first(70), "safe85": first(85)})


@app.get("/api/matches")
def matches(season: int | None = None):
    m = matches_table()
    season = season or int(m.season_year.max())
    s = m[m.season_year == season].sort_values("date", ascending=False)
    rows = []
    for _, r in s.iterrows():
        margin = (f"by {int(r.win_by_runs)} runs" if pd.notna(r.win_by_runs) else
                  f"by {int(r.win_by_wickets)} wickets" if pd.notna(r.win_by_wickets) else "")
        rows.append({"id": r.match_id, "date": r.date, "team1": r.team1, "team2": r.team2, "venue": r.venue,
                     "winner": r.winner, "result": r.result, "margin": margin, "stage": r.stage,
                     "number": r.match_number})
    return clean({"season": season, "matches": rows})


@app.get("/api/match/{match_id}")
def match(match_id: str):
    curve = wt.match_win_curve(wt.states(), match_id)
    if curve.empty:
        raise HTTPException(404, "Match not found")
    tp = wt.turning_points(curve, n=6)
    t1, t2 = curve.batting_team.iloc[0], curve.bowling_team.iloc[0]
    inn = load_tables("ipl")["innings"]
    totals = inn[(inn.match_id == match_id) & ~inn.is_super_over].set_index("innings")
    pts = [{"x": (b.legal_balls / 6) + (20 if b.innings == 2 else 0), "p": b.p_team1 * 100,
            "inn": int(b.innings), "over": int(b.over), "ball": int(b.legal_ball), "score": f"{b.runs}/{b.wickets}",
            "wicket": bool(b.event_wicket), "runs": int(b.event_runs),
            "label": (f"{b.player_out} out" if b.event_wicket else f"{b.batter} {int(b.event_runs)}")
            if b.ball_idx > 0 else "start"}
           for _, b in curve.iterrows()]
    i2 = curve[curve.innings == 2]
    winner = curve.winner.iloc[0]
    low_for_winner = None
    if pd.notna(winner) and len(curve):
        p_w = curve.p_team1 if winner == t1 else 1 - curve.p_team1
        k = p_w.idxmin()
        low_for_winner = {"pct": float(p_w[k] * 100), "inn": int(curve.loc[k].innings),
                          "over": f"{int(curve.loc[k].over)}.{int(curve.loc[k].legal_ball)}"}
    return clean({
        "id": match_id, "team1": t1, "team2": t2, "venue": curve.venue.iloc[0], "date": curve.date.iloc[0],
        "winner": winner, "totals": {int(k): f"{int(v.runs)}/{int(v.wickets)}" for k, v in totals.iterrows()},
        "points": pts,
        "turning": [{"inn": int(r.innings), "at": f"{int(r.over)}.{int(r.legal_ball)}",
                     "what": r.description.split(": ", 1)[1], "swing": float(r.swing), "for": r.swing_for}
                    for _, r in tp.iterrows()],
        "winner_low": low_for_winner,
        "chase_started_at": float(i2.p_team1.iloc[0] * 100) if len(i2) else None,
    })


@app.get("/api/batters")
def batters():
    return clean(br.batter_list())


@app.get("/api/batter/{name}")
def batter(name: str, since: int = Query(2024, ge=2008, le=2100)):
    try:
        return clean(br.batter_report(name, since=since))
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.get("/api/model")
def model():
    r = json.loads((OUTPUTS_DIR / "win_prob" / "metrics.json").read_text())
    return clean({"split": r["split"], "overall": r["test_overall"], "calibration": r["calibration_test"],
                  "innings": {i: {k: r[f"innings_{i}"][k] for k in ("model", "test_final_by_phase", "test_matches")}
                              for i in (1, 2)}})


# ---------------------------------------------------------------------------
# Frontend (plain HTML/CSS/JS in web/, no build step, works offline)
@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def main() -> None:
    import uvicorn
    print("Cricket Brain running at http://127.0.0.1:8000  (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
