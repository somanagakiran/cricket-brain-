"""Unit tests for the Cricsheet parser using a tiny hand-written match."""
import json

from src.ingest.parse import clean_team, clean_venue, parse_match

MINI_MATCH = {
    "info": {
        "dates": ["2019-04-01"], "season": "2019", "match_type": "T20", "gender": "male", "overs": 20,
        "teams": ["Delhi Daredevils", "Mumbai Indians"],
        "venue": "Feroz Shah Kotla, Delhi", "city": "Delhi",
        "toss": {"winner": "Mumbai Indians", "decision": "field"},
        "outcome": {"winner": "Delhi Daredevils", "by": {"runs": 3}},
        "players": {"Delhi Daredevils": ["A", "B"], "Mumbai Indians": ["X", "Y"]},
        "registry": {"people": {"A": "a1", "B": "b1", "X": "x1", "Y": "y1"}},
    },
    "innings": [
        {"team": "Delhi Daredevils", "overs": [{"over": 0, "deliveries": [
            {"batter": "A", "bowler": "X", "non_striker": "B", "runs": {"batter": 4, "extras": 0, "total": 4}},
            {"batter": "A", "bowler": "X", "non_striker": "B", "runs": {"batter": 0, "extras": 1, "total": 1},
             "extras": {"wides": 1}},
            {"batter": "A", "bowler": "X", "non_striker": "B", "runs": {"batter": 1, "extras": 1, "total": 2},
             "extras": {"noballs": 1}},
        ]}]},
        {"team": "Mumbai Indians", "overs": [{"over": 0, "deliveries": [
            {"batter": "X", "bowler": "A", "non_striker": "Y", "runs": {"batter": 1, "extras": 0, "total": 1}},
            {"batter": "Y", "bowler": "A", "non_striker": "X", "runs": {"batter": 0, "extras": 0, "total": 0},
             "wickets": [{"player_out": "X", "kind": "run out", "fielders": [{"name": "B"}]}]},
            {"batter": "Y", "bowler": "A", "non_striker": "X", "runs": {"batter": 0, "extras": 0, "total": 0},
             "wickets": [{"player_out": "Y", "kind": "bowled"}]},
        ]}]},
    ],
}


def _parse(tmp_path):
    f = tmp_path / "999.json"
    f.write_text(json.dumps(MINI_MATCH))
    return parse_match(f, "ipl")


def test_name_cleaning():
    assert clean_team("Kings XI Punjab") == "Punjab Kings"
    assert clean_venue("M.Chinnaswamy Stadium, Bengaluru") == "M Chinnaswamy Stadium"
    assert clean_venue("Feroz Shah Kotla") == "Arun Jaitley Stadium"


def test_match_row(tmp_path):
    m = _parse(tmp_path)["match"]
    assert m["match_id"] == "999"
    assert m["team1"] == "Delhi Capitals"          # renamed franchise merged
    assert m["winner"] == "Delhi Capitals"
    assert m["venue"] == "Arun Jaitley Stadium"
    assert m["win_by_runs"] == 3


def test_deliveries_and_extras(tmp_path):
    d = _parse(tmp_path)["deliveries"]
    first = [r for r in d if r["innings"] == 1]
    assert [r["is_legal"] for r in first] == [True, False, False]
    assert [r["legal_ball"] for r in first] == [1, 1, 1]  # wide and no-ball don't advance the count
    assert sum(r["total_runs"] for r in first) == 7


def test_wickets(tmp_path):
    d = _parse(tmp_path)["deliveries"]
    second = [r for r in d if r["innings"] == 2]
    run_out, bowled = second[1], second[2]
    assert run_out["is_wicket"] and not run_out["is_bowler_wicket"]
    assert run_out["fielders"] == "B"
    assert bowled["is_wicket"] and bowled["is_bowler_wicket"]


def test_innings_and_target(tmp_path):
    inn = _parse(tmp_path)["innings"]
    assert inn[0]["runs"] == 7 and inn[0]["wickets"] == 0 and inn[0]["legal_balls"] == 1
    assert inn[1]["runs"] == 1 and inn[1]["wickets"] == 2
    assert inn[1]["target_runs"] == 8  # derived: 1st-innings total + 1
