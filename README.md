# AI Cricket Brain

A cricket analysis and prediction system that runs fully offline. It learns from open ball-by-ball data
([Cricsheet](https://cricsheet.org)) and predicts what happens next in a match: win probability,
momentum, batter weaknesses, best bowler for the next over, and next-ball outcomes.

**Every prediction comes from models trained in this repo** (scikit-learn / XGBoost / PyTorch).
No external AI or LLM API is called anywhere. When new matches are played, re-download and retrain.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data pipeline

```powershell
python -m src.ingest.download --comp ipl     # download + extract Cricsheet IPL JSON
python -m src.ingest.parse --comp ipl        # JSON -> clean Parquet tables
python -m src.ingest.summary --comp ipl      # summary + sanity checks -> outputs/
pytest                                       # parser unit tests
```

Then build features and train:

```powershell
python -m src.features.build --comp ipl      # ball-by-ball match states (~25 s)
python -m src.models.win_prob --comp ipl     # train + evaluate + save win-probability models
```

To **update with new matches**, run all five commands again. The download always fetches
Cricsheet's latest zip, and the parser rebuilds the tables from scratch (takes a few seconds).

Other competitions: `--comp t20i odi test`.

### Clean tables (`data/processed/<comp>/`)

| Table | One row per | Key columns |
|---|---|---|
| `matches` | match | match_id, date, season_year, venue, team1, team2, toss, winner, result, method (D/L) |
| `innings` | innings | runs, wickets, legal_balls, target_runs, is_super_over |
| `deliveries` | ball bowled | innings, over (0-indexed), ball, legal_ball, batter, bowler, non_striker, runs_batter, extras (wides/noballs/byes/legbyes), total_runs, is_legal, is_wicket, wicket_type, player_out, is_bowler_wicket |
| `players` | player in a playing XI | match_id, team, player, player_id (stable Cricsheet ID) |

Cleaning rules:
- Renamed franchises are merged (Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, ...).
  Deccan Chargers and Sunrisers Hyderabad stay separate because they were different franchises.
- Venue names are normalised (city suffix and punctuation removed, renamed grounds merged).
- `is_wicket` excludes "retired hurt" (the batter left but was not dismissed).
- `is_bowler_wicket` excludes run outs and retirements, so it can be used for bowler stats.
- Super-over innings are kept but flagged with `is_super_over`. Models should normally drop them.

## The app (frontend + backend)

```powershell
python -m src.features.player_roles     # once: bowler types (pace/spin) + batting hands
python -m src.api.server                # then open http://127.0.0.1:8000
```

- **Backend:** FastAPI ([src/api/server.py](src/api/server.py)) serves our trained models as a small JSON API.
- **Frontend:** plain HTML/CSS/JS in [web/](web/). There's no build step, no CDN and no external fonts, so it works offline.
  It's designed as a coach's match notebook: paper, ink, scorebook rules and plain cricket language.

Pages: **Live** (scoreboard → win chance, next-ball value, next-overs plan, read from either dugout),
**Opposition** (batter report + "how to bowl to him"), **Grounds** (safe total), **Matches** (ball-by-ball review),
**How sure are we?** (test-season accuracy and calibration).

Bowler types: `data/custom/player_roles_seed.csv` holds hand-labelled key players (please verify). Every other bowler
is classified pace/spin by our own model (96% cross-validated accuracy). Put corrections in
`data/custom/player_roles_overrides.csv` (same columns) and re-run `python -m src.features.player_roles`.

## Promo video

```powershell
python -m src.api.server            # in one terminal
python -m src.promo.make_promo      # in another -> outputs/promo/cricket_brain_promo.mp4
```

This records the real app in Microsoft Edge (typing, clicking, hovering), narrated by the built-in Windows voice
"Microsoft Heera" (female, Indian English), with captions burned in. Everything runs offline. To change what is said,
edit `SCENES` in [src/promo/make_promo.py](src/promo/make_promo.py). The voice is synced to the picture using a hidden
per-scene colour marker, so re-recording never drifts.

## Coach tools (command line)

Built for coaches: each output is a decision aid, not just a number.

```powershell
# Live: where are we, what is the next ball worth, what do we need in the next N overs?
python -m src.coach.report live --innings 2 --runs 120 --wickets 4 --overs 14.0 --target 190 --venue "Wankhede Stadium" --plan-overs 3

# Planning a first innings: what total is enough at this ground?
python -m src.coach.report venue --venue "M Chinnaswamy Stadium"

# Post-match review: win % chart + turning points
python -m src.coach.report match --id latest

# Trust card: is the model honest? (calibration on the unseen test season)
python -m src.coach.report calibration
```

Add `--size instagram` before the sub-command for 1080x1080 charts. Charts go to `outputs/coach/`.

## Win Probability model (Phase 2)

| | Innings 1 (setting a total) | Innings 2 (chasing) |
|---|---|---|
| Model | Spline logistic regression (smooth) | XGBoost, monotone constraints, ±4-run smoothing |
| Features | runs vs par, projected total vs par, wickets, balls left | runs needed, balls left, wickets, required rate, need vs par, need vs remaining bowling, batting left in the tank |

Test season 2026 (never used for any decision), all balls of 70 matches:

| | Log-loss | Brier | Accuracy | AUC |
|---|---|---|---|---|
| Baseline (logistic regression on score/wickets/balls) | 0.585 | 0.203 | 66.9% | 0.758 |
| **Our model** | **0.514** | **0.174** | **73.3%** | **0.818** |

Known limits: pre-match prediction has no skill (AUC ≈ 0.5); wicket value in tight late chases
looks ~5 points too high compared with historical outcomes.

## Project layout

```
data/raw/         Cricsheet downloads (untouched)
data/processed/   clean Parquet tables
data/custom/      your own recorded data (shot direction, line & length): later phases
src/ingest/       download, parse, summary
src/features/     leak-free player ratings + ball-state features
src/coach/        coach decision tools + command-line reports
src/models/       training + prediction code
src/viz/          branded charts for social media
models/           saved trained models
outputs/          charts, reports, prediction logs
notebooks/        exploration
tests/            unit tests
```

## Roadmap

1. ✅ Data pipeline (Cricsheet → clean tables)
2. ✅ Feature engineering + Win Probability model + coach tools (planner, next-ball value, safe total, turning points)
3. ✅ Batter weakness analyzer → Opposition report with bowling plan + web app (FastAPI + hand-built frontend)
4. Momentum line
5. AI Captain (best bowler recommender)
6. Next-ball outcome predictor (XGBoost → LSTM/Transformer)
7. Field setting & line/length (needs your own recorded data)
