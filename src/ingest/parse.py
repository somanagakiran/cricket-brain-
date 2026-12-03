"""Parse Cricsheet JSON files into clean Parquet tables.

Usage (from the project root):
    python -m src.ingest.parse --comp ipl

Produces, in data/processed/<comp>/:
    matches.parquet     one row per match (teams, toss, result, venue, date)
    innings.parquet     one row per innings (totals, target)
    deliveries.parquet  one row per ball bowled (the main training table)
    players.parquet     playing XI per team per match, with Cricsheet person IDs

Cricsheet JSON layout, simplified:
    {"info": {...match metadata...},
     "innings": [{"team": "...", "overs": [{"over": 0, "deliveries": [ {...}, ... ]}]}]}
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.config import PROCESSED_DIR, RAW_DIR

# ---------------------------------------------------------------------------
# Name normalisation
# ---------------------------------------------------------------------------
# Franchises that were renamed but are the same team (same owners, same squad core).
# Deccan Chargers -> Sunrisers Hyderabad is NOT merged: it was a different franchise.
TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# Grounds that were renamed. Keys/values are after basic cleaning (see clean_venue).
VENUE_ALIASES = {
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Punjab Cricket Association Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Sheikh Zayed Stadium": "Zayed Cricket Stadium",
    "MA Chidambaram Stadium Chepauk": "MA Chidambaram Stadium",
    "Rajiv Gandhi International Stadium Uppal": "Rajiv Gandhi International Stadium",
}

# Wicket kinds that are NOT credited to the bowler.
NON_BOWLER_WICKETS = {"run out", "retired hurt", "retired out", "obstructing the field", "retired not out"}
# Kinds where the batter leaves but it is not a dismissal (does not add to "wickets").
NOT_A_DISMISSAL = {"retired hurt", "retired not out"}


def clean_team(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def clean_venue(name: str | None) -> str | None:
    """'M.Chinnaswamy Stadium, Bengaluru' -> 'M Chinnaswamy Stadium'."""
    if not name:
        return name
    v = name.split(",")[0]               # drop the city suffix
    v = v.replace(".", " ")              # 'M.Chinnaswamy' / 'Dr. Y.S.' -> spaced
    v = re.sub(r"\s+", " ", v).strip()
    return VENUE_ALIASES.get(v, v)


# ---------------------------------------------------------------------------
# Parsing one match
# ---------------------------------------------------------------------------
def parse_match(path: Path, comp: str) -> dict:
    """Return {'match': dict, 'innings': [dict], 'deliveries': [dict], 'players': [dict]}."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    info = data["info"]
    match_id = path.stem  # Cricsheet file name is the match id, e.g. "1082591"
    date = pd.Timestamp(info["dates"][0])
    teams = [clean_team(t) for t in info["teams"]]
    registry = info.get("registry", {}).get("people", {})
    outcome = info.get("outcome", {})
    event = info.get("event", {})
    toss = info.get("toss", {})

    # --- result -----------------------------------------------------------
    winner = outcome.get("winner")
    result = "normal"
    if "result" in outcome:             # "tie", "no result", "draw"
        result = outcome["result"]
        if result == "tie" and "eliminator" in outcome:
            winner = outcome["eliminator"]  # super-over winner
    by = outcome.get("by", {})

    match_row = {
        "match_id": match_id,
        "competition": comp,
        "season": str(info.get("season")),
        "season_year": date.year,        # '2007/08' style seasons are messy; the year is unambiguous
        "date": date,
        "event_name": event.get("name"),
        "match_number": event.get("match_number"),
        "stage": event.get("stage"),     # e.g. 'Final', 'Qualifier 1'
        "match_type": info.get("match_type"),
        "gender": info.get("gender"),
        "overs_limit": info.get("overs"),
        "balls_per_over": info.get("balls_per_over", 6),
        "city": info.get("city"),
        "venue_raw": info.get("venue"),
        "venue": clean_venue(info.get("venue")),
        "team1": teams[0],
        "team2": teams[1],
        "toss_winner": clean_team(toss["winner"]) if toss.get("winner") else None,
        "toss_decision": toss.get("decision"),
        "winner": clean_team(winner) if winner else None,
        "result": result,
        "win_by_runs": by.get("runs"),
        "win_by_wickets": by.get("wickets"),
        "method": outcome.get("method"),  # 'D/L' when rain-affected
        "player_of_match": ";".join(info.get("player_of_match", [])) or None,
    }

    players_rows = [
        {"match_id": match_id, "team": clean_team(team), "player": p, "player_id": registry.get(p)}
        for team, plist in info.get("players", {}).items()
        for p in plist
    ]

    innings_rows, delivery_rows = [], []
    for inn_idx, inn in enumerate(data.get("innings", []), start=1):
        batting = clean_team(inn["team"])
        bowling = teams[1] if batting == teams[0] else teams[0]
        is_super = bool(inn.get("super_over", False))
        target = inn.get("target", {})
        # Overs where the umpire genuinely allowed 7 balls (Cricsheet records these).
        miscounted = {int(k) for k in inn.get("miscounted_overs", {})}

        inn_runs = inn_wkts = inn_legal = inn_extras = 0
        for over in inn.get("overs", []):
            over_no = over["over"]  # 0-indexed, as in Cricsheet
            legal_in_over = 0
            for seq, d in enumerate(over["deliveries"], start=1):
                ex = d.get("extras", {})
                wides, noballs = ex.get("wides", 0), ex.get("noballs", 0)
                is_legal = wides == 0 and noballs == 0
                if is_legal:
                    legal_in_over += 1

                wkts = d.get("wickets", [])
                # A ball can (rarely) have 2 wicket entries, e.g. a retirement + run out.
                # We record the first real dismissal and count all of them.
                dismissals = [w for w in wkts if w.get("kind") not in NOT_A_DISMISSAL]
                w0 = dismissals[0] if dismissals else (wkts[0] if wkts else None)
                kind = w0.get("kind") if w0 else None
                fielders = None
                if w0 and w0.get("fielders"):
                    fielders = ";".join(f.get("name", "") for f in w0["fielders"])

                runs = d["runs"]
                delivery_rows.append({
                    "match_id": match_id,
                    "date": date,
                    "season_year": date.year,
                    "venue": match_row["venue"],
                    "innings": inn_idx,
                    "is_super_over": is_super,
                    "over": over_no,
                    "ball": seq,                      # delivery sequence in over (incl. wides/no-balls)
                    "legal_ball": legal_in_over,      # legal balls bowled in this over so far
                    "over_miscounted": over_no in miscounted,
                    "batting_team": batting,
                    "bowling_team": bowling,
                    "batter": d["batter"],
                    "bowler": d["bowler"],
                    "non_striker": d["non_striker"],
                    "batter_id": registry.get(d["batter"]),
                    "bowler_id": registry.get(d["bowler"]),
                    "runs_batter": runs["batter"],
                    "extras": runs["extras"],
                    "total_runs": runs["total"],
                    "wides": wides,
                    "noballs": noballs,
                    "byes": ex.get("byes", 0),
                    "legbyes": ex.get("legbyes", 0),
                    "penalty": ex.get("penalty", 0),
                    "is_legal": is_legal,
                    "is_wicket": bool(dismissals),
                    "n_wickets": len(dismissals),
                    "wicket_type": kind,
                    "player_out": w0.get("player_out") if w0 else None,
                    "fielders": fielders,
                    "is_bowler_wicket": bool(dismissals) and kind not in NON_BOWLER_WICKETS,
                })
                inn_runs += runs["total"]
                inn_wkts += len(dismissals)
                inn_legal += int(is_legal)
                inn_extras += runs["extras"]

        innings_rows.append({
            "match_id": match_id,
            "innings": inn_idx,
            "is_super_over": is_super,
            "batting_team": batting,
            "bowling_team": bowling,
            "runs": inn_runs + inn.get("penalty_runs", {}).get("pre", 0) + inn.get("penalty_runs", {}).get("post", 0),
            "wickets": inn_wkts,
            "legal_balls": inn_legal,
            "extras": inn_extras,
            "target_runs": target.get("runs"),     # present in newer files; may be DLS-revised
            "target_overs": target.get("overs"),
        })

    # Older files have no explicit target: it is 1st-innings total + 1, full overs.
    if len(innings_rows) >= 2 and innings_rows[1]["target_runs"] is None and not innings_rows[1]["is_super_over"]:
        innings_rows[1]["target_runs"] = innings_rows[0]["runs"] + 1
        innings_rows[1]["target_overs"] = match_row["overs_limit"]

    return {"match": match_row, "innings": innings_rows, "deliveries": delivery_rows, "players": players_rows}


# ---------------------------------------------------------------------------
# Building the tables
# ---------------------------------------------------------------------------
def build_tables(comp: str) -> dict[str, pd.DataFrame]:
    src_dir = RAW_DIR / comp
    files = sorted(src_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON files in {src_dir}. Run: python -m src.ingest.download --comp {comp}")

    matches, innings, deliveries, players, failed = [], [], [], [], []
    for f in tqdm(files, desc=f"parsing {comp}"):
        try:
            out = parse_match(f, comp)
        except Exception as e:  # one broken file should not stop the whole build
            failed.append((f.name, repr(e)))
            continue
        matches.append(out["match"])
        innings.extend(out["innings"])
        deliveries.extend(out["deliveries"])
        players.extend(out["players"])

    if failed:
        print(f"WARNING: {len(failed)} files failed to parse, e.g. {failed[:3]}")

    tables = {
        "matches": pd.DataFrame(matches).sort_values(["date", "match_id"]).reset_index(drop=True),
        "innings": pd.DataFrame(innings),
        "deliveries": pd.DataFrame(deliveries),
        "players": pd.DataFrame(players),
    }
    # Order deliveries chronologically - important for time-based features later.
    tables["deliveries"] = tables["deliveries"].sort_values(
        ["date", "match_id", "innings", "over", "ball"], kind="stable").reset_index(drop=True)
    # Small categorical-ish columns compress better and load faster as 'category'.
    for col in ["venue", "batting_team", "bowling_team", "wicket_type"]:
        tables["deliveries"][col] = tables["deliveries"][col].astype("category")
    return tables


def save_tables(tables: dict[str, pd.DataFrame], comp: str) -> Path:
    out_dir = PROCESSED_DIR / comp
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        # CSV copy of the small tables for quick inspection in Excel.
        if name != "deliveries":
            df.to_csv(out_dir / f"{name}.csv", index=False)
    return out_dir


def load_tables(comp: str = "ipl") -> dict[str, pd.DataFrame]:
    """Helper used by every later module: load the clean tables for a competition."""
    d = PROCESSED_DIR / comp
    return {n: pd.read_parquet(d / f"{n}.parquet") for n in ("matches", "innings", "deliveries", "players")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comp", nargs="+", default=["ipl"])
    args = p.parse_args()
    for comp in args.comp:
        tables = build_tables(comp)
        out = save_tables(tables, comp)
        sizes = ", ".join(f"{k}={len(v):,}" for k, v in tables.items())
        print(f"[{comp}] saved to {out}: {sizes}")


if __name__ == "__main__":
    main()
