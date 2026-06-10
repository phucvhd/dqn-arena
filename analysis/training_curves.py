"""Plot training-time curves from the per-round metrics CSV.

Reads the CSV written by :class:`training.trainer.Trainer` (one row per round,
columns ``round_index, steps, winner, mean_loss, epsilon, return_<i>,
survived_<i>``) and produces four panels:

1. **Returns over rounds**, one line per agent — the headline learning signal.
2. **Mean DQN loss over rounds** — should trend down/stabilise as the
   policy net catches up with its target.
3. **Epsilon decay** — sanity check that the exploration schedule reaches
   the floor by the time you expect it to.
4. **Win counts (cumulative)** — who is actually winning rounds; a single
   agent dominating means the round terminates decisively rather than via
   max_steps.

Usage::

    uv run python -m analysis.training_curves logs/training_metrics.csv
    uv run python -m analysis.training_curves logs/training_metrics.csv \\
        --window 50 --out figs/run01.png

The script is intentionally tiny and dependency-light (pandas + matplotlib)
so it can be run inside a Jupyter notebook or piped into a CI artefact.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _detect_agents(df: pd.DataFrame) -> list[int]:
    """Recover the agent ids by parsing the ``return_<i>`` column names."""
    ids: list[int] = []
    for col in df.columns:
        if col.startswith("return_"):
            try:
                ids.append(int(col.split("_", 1)[1]))
            except ValueError:
                continue
    return sorted(ids)


def plot_training_curves(
    metrics_path: Path,
    window: int = 50,
    out_path: Path | None = None,
    show: bool = True,
) -> None:
    """Render the four-panel training-summary figure.

    Args:
        metrics_path: CSV emitted by ``Trainer(metrics_path=...)``.
        window: Smoothing window for returns / loss — moving average of this
            many rounds. Set to 1 to disable smoothing.
        out_path: If given, save the figure to disk (creates parent dirs).
        show: If True, also pop a window via ``plt.show()``.
    """
    df = pd.read_csv(metrics_path)
    if df.empty:
        raise ValueError(f"metrics CSV {metrics_path} is empty")

    agent_ids = _detect_agents(df)
    rounds = df["round_index"]
    window = max(1, int(window))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax_returns, ax_loss = axes[0]
    ax_eps, ax_wins = axes[1]

    # 1. Returns ---------------------------------------------------------------
    for aid in agent_ids:
        col = f"return_{aid}"
        smoothed = df[col].rolling(window=window, min_periods=1).mean()
        ax_returns.plot(rounds, smoothed, label=f"agent {aid}")
    ax_returns.set_title(f"Round return (rolling mean, window={window})")
    ax_returns.set_xlabel("round")
    ax_returns.set_ylabel("return")
    ax_returns.legend(loc="best")
    ax_returns.grid(True, alpha=0.3)

    # 2. Loss ------------------------------------------------------------------
    loss_smoothed = df["mean_loss"].rolling(window=window, min_periods=1).mean()
    ax_loss.plot(rounds, loss_smoothed, color="tab:red")
    ax_loss.set_title(f"Mean DQN loss (rolling mean, window={window})")
    ax_loss.set_xlabel("round")
    ax_loss.set_ylabel("MSE loss")
    ax_loss.grid(True, alpha=0.3)

    # 3. Epsilon ---------------------------------------------------------------
    ax_eps.plot(rounds, df["epsilon"], color="tab:green")
    ax_eps.set_title("Exploration epsilon")
    ax_eps.set_xlabel("round")
    ax_eps.set_ylabel("epsilon")
    ax_eps.grid(True, alpha=0.3)

    # 4. Cumulative wins -------------------------------------------------------
    for aid in agent_ids:
        wins = (df["winner"] == aid).astype(int).cumsum()
        ax_wins.plot(rounds, wins, label=f"agent {aid}")
    inconclusive = (df["winner"] == -1).astype(int).cumsum()
    ax_wins.plot(rounds, inconclusive, label="no winner", linestyle="--", color="grey")
    ax_wins.set_title("Cumulative wins")
    ax_wins.set_xlabel("round")
    ax_wins.set_ylabel("wins so far")
    ax_wins.legend(loc="best")
    ax_wins.grid(True, alpha=0.3)

    fig.suptitle(f"DQN-Arena training summary — {metrics_path.name}", fontsize=13)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=120)
        print(f"saved figure -> {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot DQN training curves")
    p.add_argument("metrics_path", type=Path, help="Per-round metrics CSV")
    p.add_argument("--window", type=int, default=50, help="Smoothing window (rounds)")
    p.add_argument("--out", type=Path, default=None, help="Save figure to PNG/PDF")
    p.add_argument("--no-show", action="store_true", help="Skip plt.show() (CI-friendly)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    plot_training_curves(
        metrics_path=args.metrics_path,
        window=args.window,
        out_path=args.out,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
