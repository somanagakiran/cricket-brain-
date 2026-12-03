"""Branded charts for coaches and social media (PNG).

Sizes: "youtube" = 1920x1080, "instagram" = 1080x1080.
Colours follow a colour-blind-validated palette; text always uses ink colours, never series colours.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# --- Theme (light) ---------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"      # series 1 / "batting side good"
RED = "#e34948"       # diverging pole / "bowling side good"
NEUTRAL = "#f0efec"   # diverging midpoint
BRAND = "AI CRICKET BRAIN"
SIZES = {"youtube": (1920, 1080), "instagram": (1080, 1080)}
DIVERGING = LinearSegmentedColormap.from_list("bat_vs_bowl", [RED, NEUTRAL, BLUE])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def _figure(size: str):
    w, h = SIZES[size]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=SURFACE)
    scale = 1.0 if size == "youtube" else 0.85
    return fig, scale


def _frame(fig, title: str, subtitle: str, scale: float, footer: str = "") -> None:
    fig.text(0.04, 0.95, BRAND, fontsize=13 * scale, color=MUTED, fontweight="bold", va="top")
    fig.text(0.04, 0.905, title, fontsize=30 * scale, color=INK, fontweight="bold", va="top")
    fig.text(0.04, 0.845, subtitle, fontsize=16 * scale, color=INK_2, va="top")
    fig.text(0.04, 0.025, footer or "Built on our own trained models from open Cricsheet data",
             fontsize=11 * scale, color=MUTED)


def _short(team: str) -> str:
    """'Royal Challengers Bengaluru' -> 'RCB'."""
    special = {"Sunrisers Hyderabad": "SRH", "Punjab Kings": "PBKS", "Delhi Capitals": "DC",
               "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG", "Rajasthan Royals": "RR",
               "Mumbai Indians": "MI", "Chennai Super Kings": "CSK", "Kolkata Knight Riders": "KKR",
               "Royal Challengers Bengaluru": "RCB"}
    return special.get(team, "".join(w[0] for w in team.split()).upper())


# ---------------------------------------------------------------------------
def win_curve_chart(curve: pd.DataFrame, turning: pd.DataFrame | None, out: Path, size: str = "youtube") -> Path:
    """Ball-by-ball win % of the team batting first, with the biggest turning points labelled."""
    c = curve.copy()
    t1, t2 = c.batting_team.iloc[0], c.bowling_team.iloc[0]
    c["x"] = np.where(c.innings == 1, c.legal_balls / 6, 20 + c.legal_balls / 6)
    pct = c.p_team1 * 100

    fig, sc = _figure(size)
    ax = fig.add_axes([0.07, 0.12, 0.88, 0.66], facecolor=SURFACE)
    ax.axhline(50, color=AXIS, lw=1.2, zorder=1)
    ax.axvline(20, color=AXIS, lw=1, ls=(0, (4, 4)), zorder=1)
    ax.fill_between(c.x, pct, 50, where=pct >= 50, color=BLUE, alpha=0.10, lw=0, interpolate=True)
    ax.fill_between(c.x, pct, 50, where=pct < 50, color=RED, alpha=0.10, lw=0, interpolate=True)
    ax.plot(c.x, pct, color=BLUE, lw=2.4, zorder=3, solid_joinstyle="round")

    wk = c[c.event_wicket]
    ax.scatter(wk.x, wk.p_team1 * 100, s=70 * sc, color=INK, edgecolor=SURFACE, linewidth=2, zorder=4,
               label="Wicket")

    if turning is not None and len(turning):
        # Labels sit in fixed "lanes" in the emptier half of the chart, ordered left to right,
        # so they never collide with each other; a thin leader line points to the ball.
        top3 = turning.head(3).copy()
        top3["x"] = [c.loc[i, "x"] for i in top3.index]
        top3 = top3.sort_values("x")
        mean_y = pct.mean()
        lanes = [92, 80, 68] if mean_y < 50 else [8, 20, 32]
        for lane, (idx, r) in zip(lanes, top3.iterrows()):
            row = c.loc[idx]
            what = r.description.split(": ", 1)[1]
            tx = min(max(row.x, 4), 36)
            ax.annotate(f"{what}  ({r.swing:+.0f}% {_short(t1)})", xy=(row.x, row.p_team1 * 100),
                        xytext=(tx, lane), ha="center", va="center", fontsize=11.5 * sc, color=INK_2,
                        bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID),
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))

    ax.set_xlim(0, 40)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 41, 5), [str(v if v <= 20 else v - 20) for v in range(0, 41, 5)])
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(labelsize=12 * sc, length=0)
    ax.set_xlabel("Overs", fontsize=13 * sc)
    ax.text(10, 103, f"{_short(t1)} batting", ha="center", fontsize=13 * sc, color=INK_2)
    ax.text(30, 103, f"{_short(t2)} chasing", ha="center", fontsize=13 * sc, color=INK_2)
    ax.text(40.3, 96, f"{_short(t1)}\nahead", fontsize=12 * sc, color=INK_2, va="top")
    ax.text(40.3, 4, f"{_short(t2)}\nahead", fontsize=12 * sc, color=INK_2, va="bottom")
    ax.legend(loc="lower left", frameon=False, fontsize=12 * sc, labelcolor=INK_2)

    final = c.iloc[-1]
    res = f"{final.winner} won" if pd.notna(final.winner) else "No result"
    _frame(fig, f"Win probability: {_short(t1)} vs {_short(t2)}",
           f"{final.venue} · {pd.Timestamp(final.date).date()} · {res}  —  line = {t1} chance of winning", sc)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def planner_heatmap(plan: pd.DataFrame, title: str, subtitle: str, out: Path, size: str = "youtube") -> Path:
    """Runs × wickets grid of win % for the batting side. Blue = batting side ahead, red = bowling side."""
    fig, sc = _figure(size)
    ax = fig.add_axes([0.12, 0.14, 0.84, 0.62], facecolor=SURFACE)
    ax.grid(False)
    vals = plan.values
    ax.imshow(vals, cmap=DIVERGING, norm=TwoSlopeNorm(50, 0, 100), aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            strong = abs(v - 50) > 30
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=13 * sc,
                    color="#ffffff" if strong else INK, fontweight="bold" if 45 <= v <= 55 else "normal")
    # thin surface-coloured gaps between cells
    ax.set_xticks(np.arange(-.5, vals.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, vals.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(vals.shape[1]), [str(c) for c in plan.columns])
    ax.set_yticks(range(vals.shape[0]), [f"{w} wkt{'s' if w != 1 else ''}" for w in plan.index])
    ax.tick_params(labelsize=12 * sc, length=0)
    ax.set_xlabel("Runs scored in this period", fontsize=13 * sc)
    ax.set_ylabel("Wickets lost", fontsize=13 * sc)
    for s in ax.spines.values():
        s.set_visible(False)
    _frame(fig, title, subtitle, sc, footer="Cell = batting side's win % at the end of the period · "
                                            "blue = batting side ahead, red = bowling side ahead")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def safe_total_chart(table: pd.DataFrame, venue: str, out: Path, size: str = "youtube") -> Path:
    """Chance of defending each first-innings total at a venue."""
    fig, sc = _figure(size)
    ax = fig.add_axes([0.08, 0.13, 0.86, 0.64], facecolor=SURFACE)
    ax.plot(table.total, table.defend_win_pct, color=BLUE, lw=2.4)
    ax.scatter(table.total, table.defend_win_pct, s=40 * sc, color=BLUE, edgecolor=SURFACE, lw=2, zorder=3)
    for level in (50, 70):
        hit = table[table.defend_win_pct >= level]
        if len(hit):
            t = int(hit.total.iloc[0])
            ax.axhline(level, color=AXIS, lw=1, ls=(0, (4, 4)))
            ax.annotate(f"{level}% at {t}", xy=(t, level), xytext=(t - 18, level + 6),
                        fontsize=13 * sc, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(labelsize=12 * sc, length=0)
    ax.set_xlabel("First-innings total", fontsize=13 * sc)
    ax.set_ylabel("Chance of defending", fontsize=13 * sc)
    _frame(fig, f"What total is enough at {venue}?",
           "Chance the team batting first wins, by final total (6 wickets down) — current-era scoring", sc)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def calibration_chart(cal: pd.DataFrame, title_metrics: str, out: Path, size: str = "youtube") -> Path:
    """Predicted vs actual win rate on the unseen test season. Points on the diagonal = honest model."""
    fig, sc = _figure(size)
    ax = fig.add_axes([0.08, 0.13, 0.86, 0.64], facecolor=SURFACE)
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1.2, ls=(0, (4, 4)), label="Perfect calibration")
    ax.plot(cal.predicted * 100, cal.actual * 100, color=BLUE, lw=2.4, marker="o", ms=9,
            markeredgecolor=SURFACE, markeredgewidth=2, label="Our model (2026 test season)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.tick_params(labelsize=12 * sc, length=0)
    ax.set_xlabel("Predicted win %", fontsize=13 * sc)
    ax.set_ylabel("Actual win %", fontsize=13 * sc)
    ax.legend(loc="upper left", frameon=False, fontsize=13 * sc, labelcolor=INK_2)
    _frame(fig, "When we say 70%, does it happen 70% of the time?", title_metrics, sc)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out
