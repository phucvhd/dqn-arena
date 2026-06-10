"""Phase 6 — per-scenario analysis report.

Reads the per-round metrics CSV written by :class:`training.trainer.Trainer`
and/or the per-step log CSVs written by :class:`visualization.logger.StepLogger`,
then generates a four-panel figure and an optional markdown summary.

Panels
------
1. **Energy curves** — mean agent energy over step index, averaged over all
   logged rounds.  Lines fade out once an agent is eliminated; shows when
   energy budgets collapse.

2. **Action heatmap** — fraction of each action taken by each agent across
   all alive steps.  Reveals whether agents converge on aggression, evasion,
   foraging, or rule manipulation.

3. **Survival curves** — fraction of agents still alive at each step,
   averaged over rounds with ±1-std band.  The steeper the drop, the faster
   the culling.

4. **Rule-change timeline** — scatter of every accepted rule-change event
   (step × round), coloured by parameter.  Empty when governance was never
   triggered.

Usage::

    uv run python -m analysis.report \\
        --metrics logs/metrics_hunger.csv \\
        --steps   logs/hunger \\
        --out     figs/hunger_report.png \\
        --markdown figs/hunger_findings.md

    # metrics-only (no step CSVs):
    uv run python -m analysis.report --metrics logs/metrics_run01.csv --out figs/run01.png

    # step CSVs only (no metrics):
    uv run python -m analysis.report --steps logs/hunger --out figs/hunger_report.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ACTION_NAMES: dict[int, str] = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
    4: "EAT",
    5: "ATTACK",
    6: "PROPOSE",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_step_logs(step_dir: Path) -> pd.DataFrame:
    """Load and concatenate all step-log CSVs from *step_dir*.

    Args:
        step_dir: Directory containing ``round_*.csv`` files emitted by
            :class:`visualization.logger.StepLogger`.

    Returns:
        A single DataFrame with all rounds concatenated.

    Raises:
        FileNotFoundError: No CSV files found in *step_dir*.
        ValueError: Files were found but none could be parsed.
    """
    csvs = sorted(p for p in step_dir.iterdir() if p.suffix == ".csv")
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {step_dir}")

    frames: list[pd.DataFrame] = []
    for csv_path in csvs:
        try:
            frames.append(pd.read_csv(csv_path, low_memory=False, encoding="utf-8"))
        except Exception:
            continue

    if not frames:
        raise ValueError(f"Could not parse any CSVs from {step_dir}")

    df = pd.concat(frames, ignore_index=True)
    for col in ("action", "rule_changed", "is_alive", "energy"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "rule_changed" in df.columns:
        df["rule_changed"] = df["rule_changed"].fillna(0).astype(int)
    if "is_alive" in df.columns:
        df["is_alive"] = df["is_alive"].fillna(0).astype(int)
    if "energy" in df.columns:
        df["energy"] = df["energy"].fillna(0)
    return df


def load_metrics(metrics_path: Path) -> pd.DataFrame:
    """Load the per-round metrics CSV.

    Args:
        metrics_path: CSV written by ``Trainer(metrics_path=...)``.

    Returns:
        DataFrame with one row per round.
    """
    df = pd.read_csv(metrics_path, encoding="utf-8")
    if df.empty:
        raise ValueError(f"Metrics CSV {metrics_path} is empty")
    return df


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_energy_curves(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Mean energy per agent over step, computed from alive rows only."""
    alive = df[df["is_alive"] == 1]
    for agent_id in sorted(df["agent_id"].unique()):
        series = alive[alive["agent_id"] == agent_id].groupby("step")["energy"].mean()
        if series.empty:
            continue
        ax.plot(series.index, series.values, label=f"agent {agent_id}", linewidth=1.2)

    ax.set_title("Mean energy over steps (alive agents)")
    ax.set_xlabel("step")
    ax.set_ylabel("mean energy")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(True, alpha=0.25)


def _plot_action_heatmap(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Fraction of each of the 7 actions taken by each agent (alive steps only)."""
    alive = df[df["is_alive"] == 1].dropna(subset=["action"]).copy()
    alive["action"] = alive["action"].astype(int)
    n_actions = len(ACTION_NAMES)
    agent_ids = sorted(df["agent_id"].unique())

    heatmap = np.zeros((len(agent_ids), n_actions), dtype=float)
    for row_i, agent_id in enumerate(agent_ids):
        agent_actions = alive[alive["agent_id"] == agent_id]["action"]
        total = max(1, len(agent_actions))
        counts = agent_actions.value_counts()
        for col_j in range(n_actions):
            heatmap[row_i, col_j] = counts.get(col_j, 0) / total

    im = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd", vmin=0, vmax=heatmap.max() or 1)
    ax.set_xticks(range(n_actions))
    ax.set_xticklabels(
        [ACTION_NAMES[a] for a in range(n_actions)],
        rotation=40, ha="right", fontsize=8,
    )
    ax.set_yticks(range(len(agent_ids)))
    ax.set_yticklabels([f"agent {a}" for a in agent_ids], fontsize=8)
    ax.set_title("Action distribution (fraction, alive only)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Annotate cells with the fraction value so the chart is self-contained.
    for row_i in range(len(agent_ids)):
        for col_j in range(n_actions):
            val = heatmap[row_i, col_j]
            if val > 0.01:
                ax.text(
                    col_j, row_i, f"{val:.2f}",
                    ha="center", va="center", fontsize=6,
                    color="black" if val < 0.65 * heatmap.max() else "white",
                )


def _plot_survival_curves(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Fraction of agents alive at each step, averaged over rounds (±1-std band)."""
    n_agents = int(df["agent_id"].nunique())
    per_round_step = (
        df.groupby(["round_id", "step"])["is_alive"]
        .sum()
        .reset_index()
        .rename(columns={"is_alive": "alive_count"})
    )
    per_round_step["fraction"] = per_round_step["alive_count"] / max(1, n_agents)
    mean_frac = per_round_step.groupby("step")["fraction"].mean()
    std_frac = per_round_step.groupby("step")["fraction"].std().fillna(0)

    steps = mean_frac.index
    ax.plot(steps, mean_frac.values, color="tab:blue", linewidth=1.4, label="mean alive")
    ax.fill_between(
        steps,
        np.clip(mean_frac.values - std_frac.values, 0, 1),
        np.clip(mean_frac.values + std_frac.values, 0, 1),
        alpha=0.2, color="tab:blue", label="±1 std",
    )
    ax.set_title("Survival curves (mean ± std over rounds)")
    ax.set_xlabel("step")
    ax.set_ylabel("fraction alive")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)


def _plot_rule_change_timeline(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Scatter of rule-change events: step × round index, coloured by parameter."""
    rule_events = (
        df[df["rule_changed"] == 1][["round_id", "step", "rule_change_detail"]]
        .drop_duplicates(subset=["round_id", "step"])
        .copy()
    )

    if rule_events.empty:
        ax.text(
            0.5, 0.5, "No rule changes recorded",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=11, color="grey", style="italic",
        )
        ax.set_title("Rule-change timeline (none triggered)")
        ax.set_xlabel("step")
        ax.set_ylabel("round (index)")
        return

    # Extract the parameter name from strings like "survival_tax → -2"
    rule_events["param"] = (
        rule_events["rule_change_detail"].str.extract(r"^(\w+)")[0].fillna("unknown")
    )
    unique_params = sorted(rule_events["param"].unique())
    palette = plt.cm.Set2(np.linspace(0, 1, max(len(unique_params), 1)))
    color_map = {p: palette[i] for i, p in enumerate(unique_params)}

    # Map round_id strings to sequential integers for the y-axis.
    ordered_rounds = sorted(rule_events["round_id"].unique())
    round_index = {rid: i for i, rid in enumerate(ordered_rounds)}

    for param in unique_params:
        mask = rule_events["param"] == param
        sub = rule_events[mask]
        y_vals = [round_index[rid] for rid in sub["round_id"]]
        ax.scatter(
            sub["step"].values, y_vals,
            label=param, color=color_map[param], s=18, alpha=0.75,
        )

    ax.set_title("Rule-change timeline (accepted proposals)")
    ax.set_xlabel("step")
    ax.set_ylabel("round (index)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)


def _plot_metrics_overview(ax: plt.Axes, metrics_df: pd.DataFrame) -> None:
    """Cumulative wins per agent — quick dominance check from per-round metrics."""
    agent_cols = [c for c in metrics_df.columns if c.startswith("return_")]
    try:
        agent_ids = sorted(int(c.split("_", 1)[1]) for c in agent_cols)
    except ValueError:
        agent_ids = []

    for agent_id in agent_ids:
        wins = (metrics_df["winner"] == agent_id).astype(int).cumsum()
        ax.plot(metrics_df["round_index"], wins, label=f"agent {agent_id}", linewidth=1.2)

    inconclusive = (metrics_df["winner"] == -1).astype(int).cumsum()
    ax.plot(
        metrics_df["round_index"], inconclusive,
        label="no winner", linestyle="--", color="grey", linewidth=1.0,
    )
    ax.set_title("Cumulative wins by agent")
    ax.set_xlabel("round")
    ax.set_ylabel("wins")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(True, alpha=0.25)


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------

def _generate_markdown(
    df: pd.DataFrame | None,
    metrics_df: pd.DataFrame | None,
    scenario_name: str,
    out_path: Path,
) -> None:
    """Write a markdown findings summary to *out_path*."""
    lines: list[str] = [
        f"# DQN-Arena — {scenario_name} scenario findings",
        "",
        f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Summary",
        "",
    ]

    if metrics_df is not None:
        total_rounds = len(metrics_df)
        decisive = int((metrics_df["winner"] >= 0).sum())
        avg_steps = float(metrics_df["steps"].mean())
        lines += [
            "| Metric | Value |",
            "|--------|-------|",
            f"| Training rounds | {total_rounds} |",
            f"| Decisive rounds (single winner) | {decisive} ({100*decisive/max(1,total_rounds):.1f}%) |",
            f"| Average steps per round | {avg_steps:.1f} |",
            "",
            "## Win counts",
            "",
        ]
        win_counts = (
            metrics_df[metrics_df["winner"] >= 0]["winner"].value_counts().sort_index()
        )
        if win_counts.empty:
            lines.append("- No decisive rounds.")
        else:
            decisive_total = win_counts.sum()
            for agent_id, wins in win_counts.items():
                pct = 100 * wins / max(1, decisive_total)
                lines.append(f"- **Agent {agent_id}**: {wins} wins ({pct:.1f}%)")
    else:
        lines += [
            "_No per-round metrics CSV provided — win statistics unavailable._",
            "",
        ]

    if df is not None:
        n_rounds = df["round_id"].nunique()
        lines += [
            "",
            "## Step-log statistics",
            "",
            f"- Rounds with step detail: **{n_rounds}**",
            "",
            "### Top action per agent (alive steps only)",
            "",
        ]
        alive = df[df["is_alive"] == 1].dropna(subset=["action"]).copy()
        alive["action"] = alive["action"].astype(int)
        for agent_id in sorted(df["agent_id"].unique()):
            agent_actions = alive[alive["agent_id"] == agent_id]["action"]
            if agent_actions.empty:
                continue
            counts = agent_actions.value_counts()
            top = int(counts.idxmax())
            pct = 100 * int(counts.max()) / max(1, len(agent_actions))
            lines.append(
                f"- **Agent {agent_id}**: `{ACTION_NAMES.get(top, str(top))}` "
                f"({pct:.1f}% of alive steps)"
            )

        # Rule change summary
        rule_events = df[df["rule_changed"] == 1].drop_duplicates(subset=["round_id", "step"])
        lines += [
            "",
            "### Rule-change events",
            "",
            f"- Total accepted rule changes (across all logged rounds): **{len(rule_events)}**",
        ]
        if not rule_events.empty:
            param_counts = (
                rule_events["rule_change_detail"]
                .str.extract(r"^(\w+)")[0]
                .fillna("unknown")
                .value_counts()
            )
            for param, count in param_counts.items():
                lines.append(f"  - `{param}`: {count}×")

    lines.append("")  # trailing newline
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved findings -> {out_path}")


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def generate_report(
    steps_dir: Path | None = None,
    metrics_path: Path | None = None,
    out_path: Path | None = None,
    markdown_path: Path | None = None,
    scenario_name: str = "",
    show: bool = True,
) -> None:
    """Build and save the four-panel (or five-panel) analysis figure.

    Args:
        steps_dir: Directory of per-step CSVs.  Required for panels 1–4.
        metrics_path: Per-round metrics CSV.  When present, a fifth "cumulative
            wins" panel replaces the rule-change timeline if step data is
            absent; when both are present, all five panels are shown.
        out_path: Save the figure here (PNG/PDF).  Parent dirs are created.
        markdown_path: If given, also write a markdown findings file.
        scenario_name: Used in figure title and markdown heading.
        show: Call ``plt.show()`` after rendering (set False in CI / tests).

    Raises:
        ValueError: Neither *steps_dir* nor *metrics_path* is provided.
    """
    if steps_dir is None and metrics_path is None:
        raise ValueError("Provide at least one of --steps or --metrics.")

    df: pd.DataFrame | None = None
    metrics_df: pd.DataFrame | None = None

    if steps_dir is not None:
        df = load_step_logs(steps_dir)
    if metrics_path is not None:
        metrics_df = load_metrics(metrics_path)

    # Determine layout: 2×2 (step data only or metrics only) or 2×3 (both).
    has_steps = df is not None
    has_metrics = metrics_df is not None

    if has_steps and has_metrics:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
        ax_energy, ax_action, ax_survive = axes[0]
        ax_rule, ax_wins, ax_blank = axes[1]
        ax_blank.set_visible(False)
    elif has_steps:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        ax_energy, ax_action = axes[0]
        ax_survive, ax_rule = axes[1]
        ax_wins = None
    else:
        # Metrics-only: show win curves and summary text.
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        ax_wins, ax_blank = axes
        ax_blank.set_visible(False)
        ax_energy = ax_action = ax_survive = ax_rule = None

    if has_steps:
        assert df is not None
        _plot_energy_curves(ax_energy, df)
        _plot_action_heatmap(ax_action, df)
        _plot_survival_curves(ax_survive, df)
        _plot_rule_change_timeline(ax_rule, df)

    if has_metrics and ax_wins is not None:
        assert metrics_df is not None
        _plot_metrics_overview(ax_wins, metrics_df)

    title = f"DQN-Arena — {scenario_name} report" if scenario_name else "DQN-Arena — scenario report"
    fig.suptitle(title, fontsize=13, fontweight="bold")

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=130)
        print(f"saved figure  -> {out_path}")

    if show:
        plt.show()
    plt.close(fig)

    if markdown_path is not None:
        _generate_markdown(df, metrics_df, scenario_name or "unknown", Path(markdown_path))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a Phase 6 analysis report for a DQN-Arena training run."
    )
    p.add_argument("--steps", type=Path, default=None,
                   help="Directory of per-step log CSVs (logs/<scenario>/).")
    p.add_argument("--metrics", type=Path, default=None,
                   help="Per-round metrics CSV (logs/metrics_<scenario>.csv).")
    p.add_argument("--out", type=Path, default=None,
                   help="Save figure to this path (PNG/PDF).")
    p.add_argument("--markdown", type=Path, default=None,
                   help="Write markdown findings to this path.")
    p.add_argument("--scenario", type=str, default="",
                   help="Scenario name used in figure title and markdown heading.")
    p.add_argument("--no-show", action="store_true",
                   help="Skip plt.show() — useful in CI / headless environments.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    generate_report(
        steps_dir=args.steps,
        metrics_path=args.metrics,
        out_path=args.out,
        markdown_path=args.markdown,
        scenario_name=args.scenario,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
