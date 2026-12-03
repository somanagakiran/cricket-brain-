"""Coach reports from the command line.

Examples (run from the project root):
    # Review a played match: win % chart + where it swung
    python -m src.coach.report match --id latest

    # Live situation: where are we, what is a wicket worth, what do we need in the next 5 overs?
    python -m src.coach.report live --innings 2 --runs 120 --wickets 4 --overs 14.0 --target 190 --venue "Wankhede Stadium"

    # Planning a first innings: what total is enough at this ground?
    python -m src.coach.report venue --venue "M Chinnaswamy Stadium"

    # Model trust card: calibration on the unseen test season
    python -m src.coach.report calibration

Charts are saved under outputs/coach/.
"""
import argparse
import json

import pandas as pd

from src.coach import win_tools as wt
from src.config import OUTPUTS_DIR
from src.viz import charts

OUT = OUTPUTS_DIR / "coach"


def cmd_match(args) -> None:
    mid = wt.latest_match_id() if args.id == "latest" else args.id
    curve = wt.match_win_curve(wt.states(), mid)
    if curve.empty:
        raise SystemExit(f"match {mid} not found")
    tp = wt.turning_points(curve, n=5)
    out = OUT / f"match_{mid}"
    out.mkdir(parents=True, exist_ok=True)
    path = charts.win_curve_chart(curve, tp, out / f"win_curve_{args.size}.png", args.size)

    t1, t2 = curve.batting_team.iloc[0], curve.bowling_team.iloc[0]
    print(f"\n{t1} vs {t2} — {curve.venue.iloc[0]}, {pd.Timestamp(curve.date.iloc[0]).date()}")
    print(f"Result: {curve.winner.iloc[0]} won\n")
    print("Turning points (biggest single-ball swings):")
    for _, r in tp.iterrows():
        print(f"  {r.description:60s} {abs(r.swing):4.1f}% towards {r.swing_for}")
    i2 = curve[curve.innings == 2]
    if len(i2):
        lo = i2.loc[i2.p_team1.idxmax()] if curve.winner.iloc[0] == t2 else i2.loc[i2.p_team1.idxmin()]
        loser = t1 if curve.winner.iloc[0] == t2 else t2
        best = lo.p_team1 * 100 if loser == t1 else (1 - lo.p_team1) * 100
        print(f"\n{loser}'s highest win chance during the 2nd innings: {best:.0f}% "
              f"(over {int(lo.over)}.{int(lo.legal_ball)})")
    print(f"\nChart: {path}")


def cmd_live(args) -> None:
    s = wt.make_state(args.innings, args.runs, args.wickets, args.overs, args.target, args.venue)
    now = wt.win_pct([s])[0]
    bat = "Batting side"
    print(f"\nSituation: {args.runs}/{args.wickets} after {args.overs} overs"
          + (f", chasing {args.target}" if args.target else "") + f" at {s.venue}")
    print(f"{bat} win chance now: {now:.0f}%")
    if args.innings == 2:
        print(f"Need {int(s.runs_needed)} off {int(s.balls_left)} balls (required rate {s.rrr:.2f})")

    print("\nWhat the next ball is worth:")
    for _, r in wt.next_ball_impact(s).iterrows():
        print(f"  {r.outcome:7s} -> {r.win_pct_after:5.1f}%  ({r.change:+.1f})")

    overs = min(args.plan_overs, int(s.balls_left // 6)) or 1
    plan = wt.plan_next_overs(s, overs=overs)                    # 5-run steps for the chart
    fine = wt.plan_next_overs(s, overs=overs, run_step=1)        # 1-run steps for exact targets
    print(f"\nNext {overs} overs plan ({bat.lower()}):")
    for line in wt.plan_summary(fine, s, overs):
        print("  " + line)

    out = OUT / "live"
    out.mkdir(parents=True, exist_ok=True)
    title = f"Next {overs} overs: what do we need?"
    sub = (f"{args.runs}/{args.wickets} after {args.overs} ov" + (f", chasing {args.target}" if args.target else "")
           + f" at {s.venue} · win chance now {now:.0f}%")
    path = charts.planner_heatmap(plan, title, sub, out / f"plan_{args.size}.png", args.size)
    print(f"\nChart: {path}")


def cmd_venue(args) -> None:
    table = wt.safe_total(args.venue, wickets=args.wickets)
    venue = wt.latest_context(args.venue).venue if args.venue else "an average ground"
    out = OUT / "venue"
    out.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in venue).strip("_").lower()
    path = charts.safe_total_chart(table, venue, out / f"safe_total_{slug}_{args.size}.png", args.size)
    print(f"\nChance of defending at {venue} (finishing {args.wickets} down):")
    for _, r in table.iloc[::2].iterrows():
        print(f"  {int(r.total)}: {r.defend_win_pct:.0f}%")
    print(f"\nChart: {path}")


def cmd_calibration(args) -> None:
    r = json.loads((OUTPUTS_DIR / "win_prob" / "metrics.json").read_text())
    cal = pd.DataFrame(r["calibration_test"])
    m = r["test_overall"]["final_model"]
    sub = (f"Tested on {r['split']['test']} matches the model never saw · accuracy {m['accuracy']:.0%} · "
           f"Brier {m['brier']:.3f} · log-loss {m['log_loss']:.3f}")
    out = OUT / "model"
    out.mkdir(parents=True, exist_ok=True)
    print(charts.calibration_chart(cal, sub, out / f"calibration_{args.size}.png", args.size))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", choices=list(charts.SIZES), default="youtube")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("match", help="review a played match")
    m.add_argument("--id", default="latest", help="Cricsheet match id, or 'latest'")
    m.set_defaults(fn=cmd_match)

    lv = sub.add_parser("live", help="plan from a live scoreboard")
    lv.add_argument("--innings", type=int, choices=[1, 2], required=True)
    lv.add_argument("--runs", type=int, required=True)
    lv.add_argument("--wickets", type=int, required=True)
    lv.add_argument("--overs", type=float, required=True, help="cricket notation, 14.2 = 14 overs 2 balls")
    lv.add_argument("--target", type=int)
    lv.add_argument("--venue")
    lv.add_argument("--plan-overs", type=int, default=5)
    lv.set_defaults(fn=cmd_live)

    v = sub.add_parser("venue", help="what first-innings total is enough here?")
    v.add_argument("--venue")
    v.add_argument("--wickets", type=int, default=6)
    v.set_defaults(fn=cmd_venue)

    c = sub.add_parser("calibration", help="model trust chart")
    c.set_defaults(fn=cmd_calibration)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
