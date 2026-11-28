"""Publication-quality futsal tactical visualizations for Colab & post-match reporting.

Generates 40x20m FIFA futsal court diagrams for:
1. Team & player occupancy heatmaps
2. Pass network & shot map
3. Pitch control (Voronoi), possession & team compactness timeline
4. Player physical leaderboard (distance covered, average & top sprint speed)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from futsal.telemetry_sqlite import PLAYER_SUMMARY_BY_JERSEY_SQL

BG_COLOR = "#0f1419"
COURT_COLOR = "#1b3a4b"
LINE_COLOR = "#dbe7ee"
TEAM_A_COLOR = "#00bfff"   # Cyan / Blue
TEAM_B_COLOR = "#ff4081"   # Magenta / Pink
BALL_COLOR = "#ffd54f"     # Gold


def draw_futsal_court(ax: plt.Axes, length: float = 40.0, width: float = 20.0) -> plt.Axes:
    """Draw a scaled 40x20m FIFA futsal pitch on `ax` (y=0 far touchline, y=width near touchline)."""
    ax.set_facecolor(COURT_COLOR)
    lw = 1.4

    # Outer rectangle & halfway line
    ax.plot([0, length, length, 0, 0], [0, 0, width, width, 0], color=LINE_COLOR, lw=lw)
    ax.plot([length / 2, length / 2], [0, width], color=LINE_COLOR, lw=lw)

    # Center circle (3m radius) & spot
    theta = np.linspace(0, 2 * np.pi, 120)
    ax.plot(length / 2 + 3.0 * np.cos(theta), width / 2 + 3.0 * np.sin(theta), color=LINE_COLOR, lw=lw)
    ax.scatter([length / 2], [width / 2], color=LINE_COLOR, s=16, zorder=3)

    # Penalty areas (6m quarter circles around each post, 3.16m goal join) + 6m/10m marks + goals
    top_post = width / 2 - 1.58
    bot_post = width / 2 + 1.58
    for gx, direction in ((0.0, 1.0), (length, -1.0)):
        a1 = np.linspace(-np.pi / 2, 0.0, 50)
        a2 = np.linspace(0.0, np.pi / 2, 50)
        arc_x = np.concatenate([
            gx + direction * 6.0 * np.cos(a1),
            [gx + direction * 6.0],
            gx + direction * 6.0 * np.cos(a2),
        ])
        arc_y = np.concatenate([
            top_post + 6.0 * np.sin(a1),
            [bot_post],
            bot_post + 6.0 * np.sin(a2),
        ])
        ax.plot(arc_x, arc_y, color=LINE_COLOR, lw=lw)
        # 6m & 10m penalty marks
        ax.scatter([gx + direction * 6.0, gx + direction * 10.0], [width / 2, width / 2],
                   color=LINE_COLOR, s=14, zorder=3)
        # 3m goal mouth
        g_top, g_bot = width / 2 - 1.5, width / 2 + 1.5
        ax.plot(
            [gx, gx - direction * 0.9, gx - direction * 0.9, gx],
            [g_top, g_top, g_bot, g_bot],
            color="#90a4ae",
            lw=2.0,
        )

    ax.set_xlim(-1.5, length + 1.5)
    ax.set_ylim(width + 1.2, -1.2)  # Invert Y so y=0 (far touchline) is at top matching broadcast view
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def plot_team_heatmaps(
    run_dir: Path,
    save_path: Path | None = None,
    team_names: Mapping[str, str] | None = None,
    length: float = 40.0,
    width: float = 20.0,
) -> plt.Figure:
    """Plot smoothed 2D court occupancy heatmaps for Team A and Team B."""
    names = {"team_a": "Team A", "team_b": "Team B", **(team_names or {})}
    npz_path = Path(run_dir) / "heatmaps.npz"
    heatmaps = np.load(npz_path) if npz_path.is_file() else {}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=BG_COLOR)
    for ax, team, cmap in (
        (axes[0], "team_a", "cool"),
        (axes[1], "team_b", "spring"),
    ):
        draw_futsal_court(ax, length=length, width=width)
        grid = np.asarray(heatmaps[team], dtype=np.float32) if team in heatmaps else np.zeros((20, 40), np.float32)
        if grid.sum() > 0:
            smooth = gaussian_filter(grid, sigma=1.4)
            norm = smooth / max(float(smooth.max()), 1e-6)
            rgba = plt.get_cmap(cmap)(norm)
            rgba[..., 3] = np.clip((norm - 0.04) / 0.96, 0.0, 1.0) ** 0.7 * 0.90
            ax.imshow(
                rgba,
                extent=[0, length, width, 0],
                origin="upper",
                interpolation="bilinear",
                zorder=2,
            )
            draw_futsal_court(ax, length=length, width=width)
        else:
            ax.text(length / 2, width / 2, "No calibrated positions", color="#cbd5e1", ha="center", va="center", fontsize=10)
        ax.set_title(f"{names[team]} — Court Occupancy Heatmap", color="white", fontsize=11, pad=8, fontweight="bold")

    fig.tight_layout(pad=1.4)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, facecolor=BG_COLOR, bbox_inches="tight")
    return fig


def plot_pass_and_shot_map(
    run_dir: Path,
    save_path: Path | None = None,
    team_names: Mapping[str, str] | None = None,
    length: float = 40.0,
    width: float = 20.0,
) -> plt.Figure:
    """Plot pass connections and shot locations on the 40x20m futsal court."""
    names = {"team_a": "Team A", "team_b": "Team B", **(team_names or {})}
    run_dir = Path(run_dir)
    tracks_path = run_dir / "dashboard_tracks.csv"
    events_path = run_dir / "events.csv"
    report_path = run_dir / "match_report.json"

    tracks_df = pd.read_csv(tracks_path) if tracks_path.is_file() else pd.DataFrame()
    events_df = pd.read_csv(events_path) if events_path.is_file() else pd.DataFrame()
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}

    fig, ax = plt.subplots(figsize=(10.5, 5.4), facecolor=BG_COLOR)
    draw_futsal_court(ax, length=length, width=width)

    # Compute mean valid pitch positions per canonical player (merged by jersey when confirmed, ID otherwise)
    track_to_node: dict[int, str] = {}
    node_points: dict[str, list[tuple[float, float]]] = {}
    node_meta: dict[str, tuple[str, str]] = {}
    if not tracks_df.empty and {"track_id", "pitch_x_m", "pitch_y_m", "position_valid"} <= set(tracks_df.columns):
        valid = tracks_df[
            tracks_df["position_valid"].astype(str).str.lower().isin(["true", "1"])
            & tracks_df["pitch_x_m"].notna()
            & tracks_df["pitch_y_m"].notna()
        ]
        for tid, grp in valid.groupby("track_id"):
            team = str(grp["team"].mode().iloc[0]) if not grp["team"].mode().empty else "unknown"
            node_key = f"{team}:ID{int(tid)}"
            label = f"ID{int(tid)}"
            if "jersey_number" in grp.columns:
                jnums = pd.to_numeric(grp["jersey_number"], errors="coerce").dropna()
                if not jnums.empty:
                    jval = int(jnums.mode().iloc[0])
                    node_key = f"{team}:#{jval}"
                    label = f"#{jval}"
            track_to_node[int(tid)] = node_key
            node_meta[node_key] = (team, label)
            xs = grp["pitch_x_m"].to_numpy(float)
            ys = grp["pitch_y_m"].to_numpy(float)
            node_points.setdefault(node_key, []).extend(zip(xs.tolist(), ys.tolist()))

    node_pos: dict[str, tuple[float, float, str, str]] = {}
    for nk, pts in node_points.items():
        arr = np.asarray(pts, dtype=float)
        tm, lbl = node_meta[nk]
        node_pos[nk] = (float(arr[:, 0].mean()), float(arr[:, 1].mean()), tm, lbl)

    pass_count = 0
    shot_count = 0
    if not events_df.empty and "type" in events_df.columns:
        passes = events_df[events_df["type"] == "pass_candidate"]
        for _, ev in passes.iterrows():
            src = int(float(ev["source_id"])) if pd.notna(ev.get("source_id")) else None
            rcv = int(float(ev["receiver_id"])) if pd.notna(ev.get("receiver_id")) else None
            src_nk = track_to_node.get(src) if src is not None else None
            rcv_nk = track_to_node.get(rcv) if rcv is not None else None
            if src_nk in node_pos and rcv_nk in node_pos and src_nk != rcv_nk:
                sx, sy, tm, slbl = node_pos[src_nk]
                rx, ry, _, rlbl = node_pos[rcv_nk]
                col = TEAM_A_COLOR if ev.get("team") == "team_a" else TEAM_B_COLOR
                ax.annotate(
                    "",
                    xy=(rx, ry),
                    xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0, alpha=0.85, shrinkA=11, shrinkB=11),
                    zorder=4,
                )
                for px, py, lbl in ((sx, sy, slbl), (rx, ry, rlbl)):
                    ax.scatter([px], [py], color=col, edgecolors="white", s=220, lw=1.2, zorder=5)
                    ax.text(px, py, lbl, color="#0f1419", ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=6)
                pass_count += 1

    # Overlay confirmed Shot Made events with origin -> goal arrows
    for sev in report.get("shot_events", []):
        sx, sy = sev.get("start_x_m"), sev.get("start_y_m")
        gx, gy = sev.get("goal_x_m"), sev.get("goal_y_m")
        if None not in (sx, sy, gx, gy):
            col = TEAM_A_COLOR if sev.get("team") == "Team A" else TEAM_B_COLOR
            ax.annotate(
                "",
                xy=(gx, gy),
                xytext=(sx, sy),
                arrowprops=dict(arrowstyle="-|>", color=BALL_COLOR, lw=2.4, ls="--", alpha=0.95),
                zorder=6,
            )
            ax.scatter([sx], [sy], marker="*", s=260, color=BALL_COLOR, edgecolors=col, lw=1.3, zorder=7)
            shot_count += 1

    if pass_count == 0 and shot_count == 0:
        ax.text(
            length / 2,
            width / 2,
            "No pass or shot events detected in this clip",
            color="#cbd5e1",
            ha="center",
            va="center",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#111827", edgecolor="#475569", alpha=0.85),
        )

    ax.set_title(
        f"Pass & Shot Map ({names['team_a']} cyan vs {names['team_b']} pink | {pass_count} passes, {shot_count} shots)",
        color="white",
        fontsize=11,
        pad=10,
        fontweight="bold",
    )
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, facecolor=BG_COLOR, bbox_inches="tight")
    return fig


def plot_tactical_timeline(
    run_dir: Path,
    save_path: Path | None = None,
    team_names: Mapping[str, str] | None = None,
) -> plt.Figure:
    """Plot rolling Voronoi Pitch Control %, ball possession bands, and team convex-hull compactness."""
    names = {"team_a": "Team A", "team_b": "Team B", **(team_names or {})}
    timeline_path = Path(run_dir) / "tactical_timeline.csv"
    df = pd.read_csv(timeline_path) if timeline_path.is_file() else pd.DataFrame()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.0), sharex=True, facecolor=BG_COLOR)
    for ax in (ax1, ax2):
        ax.set_facecolor("#151c24")
        ax.tick_params(colors="#cbd5e1")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#334155")
        ax.grid(color="#24303f", linestyle="--", linewidth=0.6, alpha=0.7)

    if not df.empty and "timestamp_s" in df.columns:
        t = df["timestamp_s"].to_numpy(float)
        win = max(5, min(30, len(df) // 12 or 5))

        ctrl_a = pd.Series(df.get("team_a_control_pct", np.nan)).rolling(win, min_periods=1, center=True).mean()
        ax1.plot(t, ctrl_a, color=TEAM_A_COLOR, lw=2.0, label=f"{names['team_a']} Pitch Control %")
        ax1.axhline(50.0, color="#64748b", lw=1.0, ls=":")
        ax1.fill_between(t, 50.0, ctrl_a, where=(ctrl_a >= 50.0), color=TEAM_A_COLOR, alpha=0.22)
        ax1.fill_between(t, 50.0, ctrl_a, where=(ctrl_a < 50.0), color=TEAM_B_COLOR, alpha=0.22)
        ax1.set_ylim(0, 100)
        ax1.set_ylabel("Pitch Control (%)", color="white")
        ax1.legend(loc="upper right", facecolor="#0f1419", edgecolor="#334155", labelcolor="white")
        ax1.set_title("Voronoi Pitch Control & Team Spacing Over Time", color="white", fontsize=12, fontweight="bold", pad=8)

        hull_a = pd.Series(df.get("team_a_hull_area_m2", np.nan)).rolling(win, min_periods=1, center=True).mean()
        hull_b = pd.Series(df.get("team_b_hull_area_m2", np.nan)).rolling(win, min_periods=1, center=True).mean()
        ax2.plot(t, hull_a, color=TEAM_A_COLOR, lw=1.8, label=f"{names['team_a']} Hull Area (m²)")
        ax2.plot(t, hull_b, color=TEAM_B_COLOR, lw=1.8, label=f"{names['team_b']} Hull Area (m²)")
        ax2.set_ylabel("Team Convex Hull (m²)", color="white")
        ax2.set_xlabel("Match Time (seconds)", color="white")
        ax2.legend(loc="upper right", facecolor="#0f1419", edgecolor="#334155", labelcolor="white")
    else:
        ax1.text(0.5, 0.5, "No tactical timeline data available", color="#cbd5e1", ha="center", va="center", transform=ax1.transAxes)

    fig.tight_layout(pad=1.2)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, facecolor=BG_COLOR, bbox_inches="tight")
    return fig


def plot_player_physical_dashboard(
    run_dir: Path,
    save_path: Path | None = None,
    top_n: int = 12,
    team_names: Mapping[str, str] | None = None,
) -> plt.Figure:
    """Plot player distance covered and average vs. top sprint speed from SQLite or CSV summary."""
    run_dir = Path(run_dir)
    names = {"team_a": "Team A", "team_b": "Team B", **(team_names or {})}

    def _display_team(tm: object) -> str:
        low = str(tm).strip().lower()
        if low in ("team_a", "team a", "a"):
            return names["team_a"]
        if low in ("team_b", "team b", "b"):
            return names["team_b"]
        return str(tm)

    db_path = run_dir / "telemetry.db"
    summary_df = pd.DataFrame()
    if db_path.is_file():
        with sqlite3.connect(str(db_path)) as con:
            summary_df = pd.read_sql(PLAYER_SUMMARY_BY_JERSEY_SQL, con)

    using_jerseys = not summary_df.empty
    if not using_jerseys:
        csv_path = run_dir / "player_summary.csv"
        if csv_path.is_file():
            raw = pd.read_csv(csv_path).dropna(subset=["observed_distance_m"])
            if not raw.empty:
                summary_df = (
                    raw.groupby(["team", "track_id"], as_index=False)
                    .agg(
                        total_distance_m=("observed_distance_m", "sum"),
                        avg_speed_kmh=("mean_speed_kmh", "mean"),
                        top_sprint_speed_kmh=("max_speed_kmh", "max"),
                    )
                )
                summary_df["label"] = summary_df.apply(
                    lambda r: f"ID{int(r['track_id'])} ({_display_team(r['team'])})", axis=1
                )
    else:
        summary_df["label"] = summary_df.apply(
            lambda r: (
                f"#{int(r['jersey_number'])} {r['player_name']}"
                if r.get("player_name") and not str(r["player_name"]).startswith("#")
                else f"#{int(r['jersey_number'])} ({_display_team(r['team'])})"
            ),
            axis=1,
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=BG_COLOR)
    for ax in (ax1, ax2):
        ax.set_facecolor("#151c24")
        ax.tick_params(colors="#cbd5e1")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#334155")
        ax.grid(axis="x", color="#24303f", linestyle="--", linewidth=0.6, alpha=0.7)

    if not summary_df.empty:
        df = summary_df.sort_values("total_distance_m", ascending=False).head(top_n).iloc[::-1]
        y = np.arange(len(df))
        colors = [
            TEAM_A_COLOR if str(tm).lower() in ("team_a", "team a") else TEAM_B_COLOR
            for tm in df["team"]
        ]
        ax1.barh(y, df["total_distance_m"], color=colors, alpha=0.88, height=0.62)
        ax1.set_yticks(y)
        ax1.set_yticklabels(df["label"], color="white", fontsize=9)
        ax1.set_xlabel("Total Distance Covered (m)", color="white")
        ax1.set_title("Distance Covered (Top Active Players)", color="white", fontsize=11, fontweight="bold")
        for yi, dist in zip(y, df["total_distance_m"]):
            ax1.text(dist + 0.8, yi, f"{dist:.1f} m", color="#e2e8f0", va="center", fontsize=8.5)

        ax2.hlines(y, df["avg_speed_kmh"], df["top_sprint_speed_kmh"], color="#94a3b8", lw=2.2, zorder=2)
        ax2.scatter(df["avg_speed_kmh"], y, color="#38bdf8", s=65, label="Avg Speed (km/h)", zorder=3)
        ax2.scatter(df["top_sprint_speed_kmh"], y, color="#fbbf24", s=75, label="Top Sprint (km/h)", zorder=4)
        ax2.set_yticks(y)
        ax2.set_yticklabels([])
        ax2.set_xlabel("Speed (km/h)", color="white")
        ax2.set_title("Average vs. Top Sprint Speed", color="white", fontsize=11, fontweight="bold")
        ax2.legend(loc="lower right", facecolor="#0f1419", edgecolor="#334155", labelcolor="white")
    else:
        ax1.text(0.5, 0.5, "No player physical metrics yet", color="#cbd5e1", ha="center", va="center", transform=ax1.transAxes)
        ax2.text(0.5, 0.5, "No speed data yet", color="#cbd5e1", ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout(pad=1.4)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, facecolor=BG_COLOR, bbox_inches="tight")
    return fig


def generate_all_charts(
    run_dir: Path,
    team_names: Mapping[str, str] | None = None,
) -> dict[str, Path]:
    """Generate and save all four tactical PNG charts inside `<run_dir>/charts/`."""
    run_dir = Path(run_dir)
    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "team_heatmaps": charts_dir / "team_heatmaps.png",
        "pass_shot_map": charts_dir / "pass_shot_map.png",
        "tactical_timeline": charts_dir / "tactical_timeline.png",
        "player_physical": charts_dir / "player_physical.png",
    }

    for fn, path in (
        (lambda p: plot_team_heatmaps(run_dir, save_path=p, team_names=team_names), outputs["team_heatmaps"]),
        (lambda p: plot_pass_and_shot_map(run_dir, save_path=p, team_names=team_names), outputs["pass_shot_map"]),
        (lambda p: plot_tactical_timeline(run_dir, save_path=p, team_names=team_names), outputs["tactical_timeline"]),
        (lambda p: plot_player_physical_dashboard(run_dir, save_path=p, team_names=team_names), outputs["player_physical"]),
    ):
        fig = fn(path)
        plt.close(fig)

    return outputs
