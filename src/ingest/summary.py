"""Print (and save) a summary + sanity checks of the cleaned tables.

Usage:
    python -m src.ingest.summary --comp ipl

The sanity checks are how we trust the parser: if our ball-by-ball totals rebuild the
official match results, the deliveries table is correct.
"""
import argparse
import io
from contextlib import redirect_stdout

import pandas as pd

from src.config import OUTPUTS_DIR
from src.ingest.parse import load_tables


def section(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def summarise(comp: str) -> None:
    t = load_tables(comp)
    m, inn, d, pl = t["matches"], t["innings"], t["deliveries"], t["players"]

    section("Overview")
    print(f"Matches     : {len(m):,}")
    print(f"Innings     : {len(inn):,}  (super-over innings: {int(inn.is_super_over.sum())})")
    print(f"Deliveries  : {len(d):,}  (legal balls: {int(d.is_legal.sum()):,})")
    print(f"Date range  : {m.date.min().date()} -> {m.date.max().date()}")
    print(f"Seasons     : {m.season_year.nunique()}  ({m.season_year.min()}-{m.season_year.max()})")
    print(f"Teams       : {m.team1.nunique()}   Venues: {m.venue.nunique()}")
    print(f"Players     : {pl.player_id.nunique():,} unique (by Cricsheet ID)")

    section("Matches per season")
    print(m.groupby("season_year").size().to_string())

    section("Results")
    print(m.result.value_counts().to_string())
    print(f"Rain-affected (D/L): {int((m.method == 'D/L').sum())}")
    print(f"Toss winner chose to field: {(m.toss_decision == 'field').mean():.1%}")
    decided = m[m.winner.notna()]
    print(f"Toss winner won match: {(decided.toss_winner == decided.winner).mean():.1%}")

    section("Scoring by season (1st innings, full matches)")
    main_inn = inn[~inn.is_super_over]
    first = main_inn[main_inn.innings == 1].merge(m[["match_id", "season_year", "method"]], on="match_id")
    first = first[first.method.isna() & (first.legal_balls >= 114)]  # ~full 20 overs, no rain
    print(first.groupby("season_year").runs.agg(["mean", "max", "count"]).round(1).to_string())

    section("Ball outcome distribution (legal balls, main innings)")
    lb = d[d.is_legal & ~d.is_super_over]
    outcome = pd.Series(pd.NA, index=lb.index, dtype="object")
    outcome[lb.is_wicket] = "wicket"
    rest = ~lb.is_wicket
    outcome[rest] = lb.loc[rest, "total_runs"].clip(upper=6).astype(str)
    print((outcome.value_counts(normalize=True) * 100).round(2).to_string())

    section("Wicket types")
    print(d.wicket_type.value_counts().to_string())

    section("Top 10 run scorers")
    print(d[~d.is_super_over].groupby("batter").runs_batter.sum().nlargest(10).to_string())

    section("Top 10 wicket takers (bowler-credited)")
    print(d[~d.is_super_over].groupby("bowler").is_bowler_wicket.sum().nlargest(10).to_string())

    section("Top venues")
    print(m.venue.value_counts().head(15).to_string())

    # ------------------------------------------------------------------ checks
    section("Sanity checks")
    checks = []

    overs = d.groupby(["match_id", "innings", "over"]).agg(n=("legal_ball", "max"), mis=("over_miscounted", "any"))
    long_overs = overs[overs.n > 6]
    checks.append(("Overs with >6 legal balls are all known umpire miscounts",
                   long_overs.mis.all(), int((~long_overs.mis).sum())))
    print(f"(info) umpire-miscounted 7-ball overs: {len(long_overs)}")

    checks.append(("Every match has deliveries", m.match_id.isin(d.match_id).all(),
                   int((~m.match_id.isin(d.match_id)).sum())))

    # Rebuild the winner from our innings totals and compare to the official result.
    two = main_inn[main_inn.innings <= 2].pivot(index="match_id", columns="innings", values=["runs", "batting_team"])
    two.columns = ["r1", "r2", "t1", "t2"]
    chk = m.set_index("match_id").join(two, how="inner")
    chk = chk[(chk.result == "normal") & chk.method.isna()]
    rebuilt = chk.t1.where(chk.r1 > chk.r2, chk.t2)
    ok = (rebuilt == chk.winner)
    checks.append(("Rebuilt winner == official winner (normal, non-D/L)", ok.all(), int((~ok).sum())))

    # Margin check: 'won by N runs' should equal the run difference.
    by_runs = chk[chk.win_by_runs.notna()]
    margin_ok = (by_runs.r1 - by_runs.r2 == by_runs.win_by_runs)
    checks.append(("'Won by N runs' matches our totals", margin_ok.all(), int((~margin_ok).sum())))

    for col in ["batter", "bowler", "non_striker", "batting_team", "bowling_team"]:
        checks.append((f"No missing {col}", d[col].notna().all(), int(d[col].isna().sum())))
    checks.append(("Every batter/bowler has a Cricsheet ID",
                   d.batter_id.notna().all() and d.bowler_id.notna().all(),
                   int(d.batter_id.isna().sum() + d.bowler_id.isna().sum())))

    for name, passed, n_bad in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + ("" if passed else f"  ({n_bad} rows)"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--comp", default="ipl")
    args = p.parse_args()
    buf = io.StringIO()
    with redirect_stdout(buf):
        summarise(args.comp)
    text = buf.getvalue()
    print(text)
    out = OUTPUTS_DIR / f"data_summary_{args.comp}.txt"
    out.write_text(text, encoding="utf-8")
    print(f"(saved to {out})")


if __name__ == "__main__":
    main()
