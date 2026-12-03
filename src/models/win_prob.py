"""Win Probability model: P(batting team wins) after every ball.

Usage:
    python -m src.models.win_prob --comp ipl          # train, evaluate, save

Two separate models, because the question is different in each innings:
  * innings 1: "will this total be enough?"  (no target yet)
  * innings 2: "can they chase this target?"
For each innings we train:
  * a simple Logistic Regression baseline (score, wickets, balls only)
  * an XGBoost model with the full feature set (players left, bowlers left, venue, momentum)

Time split (no leakage):  train <= 2024 | validation 2025 (early stopping) | test 2026 (reported once)
After evaluation, a "deploy" model is refit on ALL seasons with the same settings and saved.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.config import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DIR

TRAIN_END, VAL_SEASON, TEST_SEASON = 2024, 2025, 2026

# Feature sets chosen on the 2024 + 2025 validation seasons (never on the 2026 test season).
# Lesson learned: era-relative features ("runs vs par") generalise far better than raw ones,
# because a 180 in 2026 is not the same as a 180 in 2012. Wider feature sets overfitted.
FEATURES = {
    1: ["runs_vs_par", "proj_vs_par", "wickets", "balls_left"],
    2: ["runs_needed", "balls_left", "wickets", "rrr", "need_vs_par", "need_vs_bowl", "tank_runs"],
}
BASELINE = {1: ["runs", "wickets", "balls_left", "crr"], 2: ["runs_needed", "wickets", "balls_left", "rrr"]}

# +1: win% must go up when the feature goes up (all else equal); -1: must go down.
# Guarantees the curves coaches see always make cricket sense.
MONOTONE = {
    1: {"runs_vs_par": 1, "proj_vs_par": 1, "wickets": -1},
    2: {"runs_needed": -1, "wickets": -1, "balls_left": 1, "need_vs_par": -1, "need_vs_bowl": -1,
        "tank_runs": 1},
}
# Innings 1: the spline model was both more accurate on 2025 validation (log-loss 0.599 vs 0.609)
# and smoother (99th-percentile per-ball jump 6% vs 9%). Innings 2: XGBoost was more accurate.
MODEL_CHOICE = {1: "spline_lr", 2: "xgboost"}

XGB_PARAMS = dict(n_estimators=3000, learning_rate=0.03, max_depth=4, min_child_weight=50,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, eval_metric="logloss",
                  tree_method="hist")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def add_model_features(bs: pd.DataFrame) -> pd.DataFrame:
    """Extra features derived from the ball-state table (cheap, so computed on the fly)."""
    bs = bs.copy()
    bs["proj_total"] = bs.runs + bs.bowl_exp_runs_left               # expected final score vs this attack
    bs["proj_vs_par"] = bs.proj_total - bs.venue_par                 # ...relative to this ground's par
    bs["need_vs_bowl"] = bs.runs_needed - bs.bowl_exp_runs_left      # runs needed beyond "normal" scoring
    # Strength of the team that will chase (known at the toss: its XI's batting ratings).
    opp = bs[(bs.innings == 2) & (bs.ball_idx == 0)].set_index("match_id").tank_runs
    bs["opp_bat_strength"] = bs.match_id.map(opp)
    bs["opp_bat_strength"] = bs.opp_bat_strength.fillna(bs.tank_runs)  # no 2nd innings (rain) -> neutral
    return bs


def load_states(comp: str = "ipl") -> pd.DataFrame:
    return add_model_features(pd.read_parquet(PROCESSED_DIR / comp / "ball_states.parquet"))


def trainable(bs: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for training/evaluation: decided, full-length, non-D/L matches, innings 1-2."""
    return bs[(bs.result == "normal") & bs.method.isna() & (bs.match_overs == 20)
              & bs.innings.isin([1, 2]) & bs.bat_team_won.notna()]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": int(len(y)), "log_loss": round(log_loss(y, p), 4), "brier": round(brier_score_loss(y, p), 4),
            "accuracy": round(float(((p > 0.5) == y).mean()), 4), "auc": round(roc_auc_score(y, p), 4)}


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Group predictions into bins: if the model says 70%, did ~70% actually win?"""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.cut(df.p, np.linspace(0, 1, bins + 1), include_lowest=True)
    t = df.groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def make_spline_lr():
    """Logistic regression on smooth spline curves of each feature (a simple GAM)."""
    return make_pipeline(SplineTransformer(n_knots=6, degree=3), LogisticRegression(max_iter=3000))


def make_xgb(inn: int, **overrides) -> xgb.XGBClassifier:
    feats = FEATURES[inn]
    cons = tuple(MONOTONE[inn].get(f, 0) for f in feats)
    return xgb.XGBClassifier(**{**XGB_PARAMS, **overrides}, monotone_constraints=cons)


def train_and_evaluate(comp: str = "ipl") -> dict:
    bs = trainable(load_states(comp))
    report = {"split": {"train": f"<= {TRAIN_END}", "val": VAL_SEASON, "test": TEST_SEASON}}
    preds_test = []

    for inn in (1, 2):
        d = bs[bs.innings == inn]
        tr, va, te = d[d.season_year <= TRAIN_END], d[d.season_year == VAL_SEASON], d[d.season_year == TEST_SEASON]
        feats, y = FEATURES[inn], "bat_team_won"

        # 1) Baseline: logistic regression on the classic 4 features
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        lr.fit(tr[BASELINE[inn]], tr[y])
        p_lr = lr.predict_proba(te[BASELINE[inn]])[:, 1]

        # 2) XGBoost, early-stopped on the 2025 season
        model = make_xgb(inn, early_stopping_rounds=150)
        model.fit(tr[feats], tr[y], eval_set=[(va[feats], va[y])], verbose=False)
        best_n = model.best_iteration + 1
        # Evaluate exactly what we ship: innings 2 uses the smoothed chase prediction.
        p_xgb = _smoothed_chase(te, model) if inn == 2 else model.predict_proba(te[feats])[:, 1]

        # 3) Spline logistic regression: smooth curves per feature
        spl = make_spline_lr().fit(tr[feats], tr[y])
        p_spl = spl.predict_proba(te[feats])[:, 1]

        # The chosen model per innings (decided on 2024/2025 validation, see MODEL_CHOICE)
        p_final = p_spl if MODEL_CHOICE[inn] == "spline_lr" else p_xgb

        report[f"innings_{inn}"] = {
            "model": MODEL_CHOICE[inn],
            "train_rows": len(tr), "test_matches": int(te.match_id.nunique()), "xgb_trees": best_n,
            "test_baseline_logreg": metrics(te[y].values, p_lr),
            "test_xgboost": metrics(te[y].values, p_xgb),
            "test_spline_lr": metrics(te[y].values, p_spl),
            "test_final_by_phase": {ph: metrics(te[y].values[m_], p_final[m_])
                                    for ph in ("powerplay", "middle", "death")
                                    for m_ in [(te.phase == ph).values]},
            "xgb_feature_importance": dict(sorted(zip(feats, map(float, model.feature_importances_.round(4))),
                                                  key=lambda kv: -kv[1])),
        }
        if inn == 1:  # ball 0 of innings 1 = pre-match prediction
            pm = (te.ball_idx == 0).values
            report["pre_match_test"] = metrics(te[y].values[pm], p_final[pm])
        preds_test.append(pd.DataFrame({"innings": inn, "y": te[y].values, "p_final": p_final, "p_lr": p_lr,
                                        "match_id": te.match_id.values}))

        # 4) Deploy model: same settings, refit on every season we have
        if MODEL_CHOICE[inn] == "spline_lr":
            joblib.dump(make_spline_lr().fit(d[feats], d[y]), MODELS_DIR / f"win_prob_inn{inn}.joblib")
        else:
            deploy = make_xgb(inn, n_estimators=best_n)
            deploy.fit(d[feats], d[y], verbose=False)
            deploy.save_model(MODELS_DIR / f"win_prob_inn{inn}.json")
        joblib.dump(lr, MODELS_DIR / f"win_prob_inn{inn}_baseline.joblib")

    pt = pd.concat(preds_test)
    report["test_overall"] = {"baseline_logreg": metrics(pt.y.values, pt.p_lr.values),
                              "final_model": metrics(pt.y.values, pt.p_final.values)}
    report["calibration_test"] = calibration_table(pt.y.values, pt.p_final.values).round(4).to_dict("list")

    out_dir = OUTPUTS_DIR / "win_prob"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    (MODELS_DIR / "win_prob_meta.json").write_text(json.dumps(
        {"features": FEATURES, "trained_through": int(bs.season_year.max()), "test_metrics": report["test_overall"]},
        indent=2))
    pt.to_parquet(out_dir / "test_predictions.parquet", index=False)
    return report


# ---------------------------------------------------------------------------
# Prediction (used by coach tools, charts and the dashboard)
# ---------------------------------------------------------------------------
_MODELS: dict = {}


def get_model(inn: int):
    """Load the saved deploy model once and keep it in memory (instant predictions)."""
    if inn not in _MODELS:
        if MODEL_CHOICE[inn] == "spline_lr":
            _MODELS[inn] = joblib.load(MODELS_DIR / f"win_prob_inn{inn}.joblib")
        else:
            m = xgb.XGBClassifier()
            m.load_model(MODELS_DIR / f"win_prob_inn{inn}.json")
            _MODELS[inn] = m
    return _MODELS[inn]


SMOOTH_RUNS = 4  # innings-2 predictions are averaged over runs_needed ± 4 (see _smoothed_chase)


def _smoothed_chase(X: pd.DataFrame, model=None) -> np.ndarray:
    """Average the chase model over nearby 'runs needed' values.

    Tree models jump when a feature crosses a split point, so one extra run can swing the
    output by 10%+. Averaging over ±4 runs removes those steps. Validation cost: log-loss
    0.4010 -> 0.4022 on 2025, a price worth paying for curves coaches can trust ball by ball.
    """
    model, feats, ps = model or get_model(2), FEATURES[2], []
    for o in range(-SMOOTH_RUNS, SMOOTH_RUNS + 1):
        Z = X[feats].copy()
        Z["runs_needed"] += o
        Z["need_vs_par"] += o
        Z["need_vs_bowl"] += o
        Z["rrr"] = Z.runs_needed * 6 / Z.balls_left.clip(lower=1)
        ps.append(model.predict_proba(Z)[:, 1])
    return np.mean(ps, axis=0)


def predict_bat_win(states: pd.DataFrame) -> np.ndarray:
    """P(batting team wins) for each row (rows may mix innings 1 and 2)."""
    out = np.full(len(states), np.nan)
    for inn in (1, 2):
        mask = (states.innings == inn).values
        if mask.any():
            X = states.loc[mask]
            out[mask] = (_smoothed_chase(X) if inn == 2 and MODEL_CHOICE[2] == "xgboost"
                         else get_model(inn).predict_proba(X[FEATURES[inn]])[:, 1])
    # Innings 2 is decided once the target is reached / balls or wickets run out.
    if "runs_needed" in states:
        done2 = (states.innings == 2).values
        won = done2 & (states.runs_needed <= 0).values
        lost = done2 & ~won & ((states.balls_left <= 0) | (states.wickets >= 10)).values
        out[won], out[lost] = 1.0, 0.0
    return out


def match_win_curve(bs: pd.DataFrame, match_id: str) -> pd.DataFrame:
    """Ball-by-ball win % for the team batting first, for one match."""
    s = bs[(bs.match_id == match_id) & bs.innings.isin([1, 2])].copy()
    p_bat = predict_bat_win(s)
    s["p_team1"] = np.where(s.innings == 1, p_bat, 1 - p_bat)  # team1 = team batting first
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--comp", default="ipl")
    args = p.parse_args()
    r = train_and_evaluate(args.comp)
    print(json.dumps({k: r[k] for k in ("test_overall", "pre_match_test")}, indent=2))
    for inn in (1, 2):
        ri = r[f"innings_{inn}"]
        print(f"\nInnings {inn}: chosen={ri['model']}  test matches={ri['test_matches']}")
        print("  baseline :", ri["test_baseline_logreg"])
        print("  xgboost  :", ri["test_xgboost"])
        print("  spline_lr:", ri["test_spline_lr"])
        for ph, mm in ri["test_final_by_phase"].items():
            print(f"    final/{ph:9s}", mm)
    print("\nCalibration (test):")
    print(pd.DataFrame(r["calibration_test"]).to_string())


if __name__ == "__main__":
    main()
