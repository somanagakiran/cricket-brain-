"""Player roles: batting hand and bowling type.

Cricsheet does not record whether a bowler is pace or spin, or which hand a batter uses.
We build that table in three layers (later layers win):

  1. inferred  - a classifier WE train decides pace vs spin for every bowler from how they are used
                 (spinners bowl mostly in the middle overs, stumpings only happen off spin, etc.)
  2. seed      - data/custom/player_roles_seed.csv: hand-labelled key players (please verify)
  3. overrides - data/custom/player_roles_overrides.csv: YOUR corrections (same columns as the seed)

Usage:
    python -m src.features.player_roles
Output: data/custom/player_roles.csv
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CUSTOM_DIR
from src.ingest.parse import load_tables

SEED = CUSTOM_DIR / "player_roles_seed.csv"
OVERRIDES = CUSTOM_DIR / "player_roles_overrides.csv"
OUT = CUSTOM_DIR / "player_roles.csv"

SPIN_TYPES = {"off-spin", "leg-spin", "left-arm orthodox", "left-arm wrist-spin"}
PACE_TYPES = {"right-arm pace", "left-arm pace"}
MIN_BALLS = 60


def bowl_group(bowl_type: str | None) -> str | None:
    if bowl_type in SPIN_TYPES:
        return "spin"
    if bowl_type in PACE_TYPES:
        return "pace"
    return bowl_type if bowl_type in ("pace", "spin") else None


def bowler_usage_features(d: pd.DataFrame) -> pd.DataFrame:
    """How each bowler is used - the signal that separates pace from spin."""
    d = d[~d.is_super_over]
    legal = d[d.is_legal]
    g = legal.groupby("bowler")
    f = pd.DataFrame({
        "balls": g.size(),
        "share_pp": g.over.apply(lambda o: (o <= 5).mean()),
        "share_mid": g.over.apply(lambda o: o.between(6, 14).mean()),
        "share_death": g.over.apply(lambda o: (o >= 15).mean()),
        "share_over1": g.over.apply(lambda o: (o == 0).mean()),
        "rpb": g.total_runs.mean(),
        "wpb": g.is_bowler_wicket.mean(),
    })
    w = d[d.is_bowler_wicket].groupby("bowler").wicket_type
    f["stumped_share"] = w.apply(lambda s: (s == "stumped").mean()).reindex(f.index).fillna(0)
    f["bowled_lbw_share"] = w.apply(lambda s: s.isin(["bowled", "lbw"]).mean()).reindex(f.index).fillna(0)
    f["wide_rate"] = d.groupby("bowler").wides.apply(lambda x: (x > 0).mean()).reindex(f.index)
    f["legbye_rate"] = d.groupby("bowler").legbyes.apply(lambda x: (x > 0).mean()).reindex(f.index)
    return f[f.balls >= MIN_BALLS]


FEATS = ["share_pp", "share_mid", "share_death", "share_over1", "rpb", "wpb", "stumped_share",
         "bowled_lbw_share", "wide_rate", "legbye_rate"]


def build_roles() -> tuple[pd.DataFrame, float]:
    d = load_tables("ipl")["deliveries"]
    usage = bowler_usage_features(d)
    seed = pd.read_csv(SEED, dtype=str).fillna("")
    seed["bowl_group"] = seed.bowl_type.map(bowl_group)

    # Train pace-vs-spin on the hand-labelled bowlers, check with cross-validation.
    lab = usage.join(seed.set_index("player")[["bowl_group"]], how="inner").dropna(subset=["bowl_group"])
    y = (lab.bowl_group == "spin").astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    cv_acc = float(cross_val_score(clf, lab[FEATS], y, cv=5).mean())
    clf.fit(lab[FEATS], y)

    p_spin = clf.predict_proba(usage[FEATS])[:, 1]
    roles = pd.DataFrame({"player": usage.index, "bat_hand": "",
                          "bowl_type": "", "bowl_group": ["spin" if p > 0.5 else "pace" for p in p_spin],
                          "confidence": [round(max(p, 1 - p), 2) for p in p_spin], "source": "inferred"})

    def apply(layer: pd.DataFrame, source: str) -> None:
        nonlocal roles
        layer = layer.copy()
        layer["bowl_group"] = layer.bowl_type.map(bowl_group)
        roles = roles.set_index("player")
        for _, r in layer.iterrows():
            row = roles.loc[r.player] if r.player in roles.index else pd.Series(
                {"bat_hand": "", "bowl_type": "", "bowl_group": None, "confidence": None, "source": source})
            if r.bat_hand:
                row["bat_hand"] = r.bat_hand
            if r.bowl_type:
                row["bowl_type"], row["bowl_group"], row["confidence"] = r.bowl_type, r.bowl_group, 1.0
            row["source"] = source
            roles.loc[r.player] = row
        roles = roles.reset_index()

    apply(seed, "seed")
    if OVERRIDES.exists():
        apply(pd.read_csv(OVERRIDES, dtype=str).fillna(""), "override")
    roles = roles.sort_values("player").reset_index(drop=True)
    return roles, cv_acc


def load_roles() -> pd.DataFrame:
    if not OUT.exists():
        main()
    return pd.read_csv(OUT, dtype={"bat_hand": str, "bowl_type": str}).fillna({"bat_hand": "", "bowl_type": ""})


def main() -> None:
    roles, acc = build_roles()
    roles.to_csv(OUT, index=False)
    print(f"pace/spin classifier cross-validated accuracy on labelled bowlers: {acc:.1%}")
    print(roles.source.value_counts().to_string())
    inf = roles[roles.source == "inferred"]
    print(f"inferred bowlers: {len(inf)} (spin: {(inf.bowl_group == 'spin').sum()}), "
          f"low confidence (<0.75): {(inf.confidence < 0.75).sum()}")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
