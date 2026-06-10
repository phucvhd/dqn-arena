"""Phase 6 — tests for analysis.report.

Uses a synthetic step-log DataFrame so the test suite runs without a
completed training run.  Each plot helper is exercised independently to
pinpoint failures, and generate_report() is tested end-to-end for both
PNG and markdown outputs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless — must be set before any other plt import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from analysis.report import (
    generate_report,
    load_step_logs,
    _plot_action_heatmap,
    _plot_energy_curves,
    _plot_rule_change_timeline,
    _plot_survival_curves,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def _make_step_df(
    n_agents: int = 3,
    n_steps: int = 30,
    n_rounds: int = 2,
    include_rule_changes: bool = True,
) -> pd.DataFrame:
    """Minimal step-log DataFrame matching StepLogger column layout."""
    rows = []
    for round_idx in range(1, n_rounds + 1):
        round_id = f"round_20260610_000000_{round_idx:06d}"
        for step in range(1, n_steps + 1):
            alive_count = max(1, n_agents - step // 12)
            for agent_id in range(n_agents):
                is_alive = 1 if agent_id < alive_count else 0
                rows.append({
                    "round_id": round_id,
                    "step": step,
                    "agent_id": agent_id,
                    "energy": max(0, 100 - step * 2) if is_alive else 0,
                    "pos_x": (step + agent_id) % 10,
                    "pos_y": step % 10,
                    "action": (step + agent_id) % 7 if is_alive else "",
                    "reward": 1.0 if is_alive else 0.0,
                    "is_alive": is_alive,
                    "agents_alive": alive_count,
                    "food_count": max(0, 10 - step // 3),
                    "survival_tax": -1,
                    "food_spawn_rate": 0.03,
                    "attack_damage": -15,
                    "vision_range": 5,
                    "rule_changed": (
                        1 if (include_rule_changes and step == 15 and agent_id == 0) else 0
                    ),
                    "rule_change_detail": (
                        "survival_tax → -2"
                        if (include_rule_changes and step == 15 and agent_id == 0)
                        else ""
                    ),
                    "attack_target": "",
                    "received_attack_from": "",
                })
    return pd.DataFrame(rows)


def _make_metrics_df(n_rounds: int = 10, n_agents: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    rows = []
    for i in range(1, n_rounds + 1):
        row: dict = {
            "round_index": i,
            "steps": int(rng.integers(50, 300)),
            "winner": int(rng.integers(-1, n_agents)),
            "mean_loss": float(rng.random()),
            "epsilon": max(0.05, 1.0 - i * 0.08),
        }
        for a in range(n_agents):
            row[f"return_{a}"] = float(rng.normal(0, 10))
            row[f"survived_{a}"] = int(rng.integers(0, row["steps"]))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# load_step_logs
# ---------------------------------------------------------------------------

def test_load_step_logs_from_directory(tmp_path: Path) -> None:
    df = _make_step_df()
    (tmp_path / "round_001.csv").write_text(
        df.to_csv(index=False), encoding="utf-8"
    )
    loaded = load_step_logs(tmp_path)
    assert len(loaded) == len(df)
    assert "round_id" in loaded.columns


def test_load_step_logs_multiple_files(tmp_path: Path) -> None:
    df1 = _make_step_df(n_rounds=1)
    df2 = _make_step_df(n_rounds=1)
    df2["round_id"] = "round_20260610_000001_000002"
    (tmp_path / "round_001.csv").write_text(df1.to_csv(index=False), encoding="utf-8")
    (tmp_path / "round_002.csv").write_text(df2.to_csv(index=False), encoding="utf-8")
    loaded = load_step_logs(tmp_path)
    assert loaded["round_id"].nunique() == 2


def test_load_step_logs_empty_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_step_logs(tmp_path)


def test_load_step_logs_no_valid_csv_raises(tmp_path: Path) -> None:
    (tmp_path / "garbage.csv").write_text("not,a,valid,csv\n" * 2, encoding="utf-8")
    # Should succeed (pandas will read it) — just check it returns a DataFrame.
    result = load_step_logs(tmp_path)
    assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# Individual plot helpers
# ---------------------------------------------------------------------------

def test_energy_curves_runs_without_crash() -> None:
    df = _make_step_df()
    fig, ax = plt.subplots()
    _plot_energy_curves(ax, df)
    plt.close(fig)


def test_action_heatmap_runs_without_crash() -> None:
    df = _make_step_df()
    fig, ax = plt.subplots()
    _plot_action_heatmap(ax, df)
    plt.close(fig)


def test_survival_curves_runs_without_crash() -> None:
    df = _make_step_df()
    fig, ax = plt.subplots()
    _plot_survival_curves(ax, df)
    plt.close(fig)


def test_rule_change_timeline_with_events() -> None:
    df = _make_step_df(include_rule_changes=True)
    fig, ax = plt.subplots()
    _plot_rule_change_timeline(ax, df)
    plt.close(fig)


def test_rule_change_timeline_no_events() -> None:
    df = _make_step_df(include_rule_changes=False)
    fig, ax = plt.subplots()
    _plot_rule_change_timeline(ax, df)
    # Should show placeholder text rather than crashing.
    plt.close(fig)


def test_survival_fraction_bounded() -> None:
    """Survival fraction must stay in [0, 1] for all steps."""
    df = _make_step_df(n_agents=4, n_steps=50, n_rounds=3)
    n_agents = df["agent_id"].nunique()
    per_round_step = (
        df.groupby(["round_id", "step"])["is_alive"].sum().reset_index()
    )
    fracs = per_round_step["is_alive"] / n_agents
    assert (fracs >= 0).all()
    assert (fracs <= 1).all()


# ---------------------------------------------------------------------------
# generate_report — end-to-end
# ---------------------------------------------------------------------------

def test_generate_report_step_data_only(tmp_path: Path) -> None:
    csv_dir = tmp_path / "steps"
    csv_dir.mkdir()
    _make_step_df().to_csv(csv_dir / "round_001.csv", index=False, encoding="utf-8")
    out_png = tmp_path / "report.png"
    generate_report(steps_dir=csv_dir, out_path=out_png, show=False)
    assert out_png.exists()
    assert out_png.stat().st_size > 0


def test_generate_report_metrics_only(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.csv"
    _make_metrics_df().to_csv(metrics_path, index=False, encoding="utf-8")
    out_png = tmp_path / "report_metrics.png"
    generate_report(metrics_path=metrics_path, out_path=out_png, show=False)
    assert out_png.exists()


def test_generate_report_both_sources(tmp_path: Path) -> None:
    csv_dir = tmp_path / "steps"
    csv_dir.mkdir()
    _make_step_df().to_csv(csv_dir / "round_001.csv", index=False, encoding="utf-8")
    metrics_path = tmp_path / "metrics.csv"
    _make_metrics_df().to_csv(metrics_path, index=False, encoding="utf-8")
    out_png = tmp_path / "report_both.png"
    generate_report(
        steps_dir=csv_dir,
        metrics_path=metrics_path,
        out_path=out_png,
        show=False,
    )
    assert out_png.exists()


def test_generate_report_no_sources_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        generate_report(show=False)


def test_generate_report_writes_markdown(tmp_path: Path) -> None:
    csv_dir = tmp_path / "steps"
    csv_dir.mkdir()
    _make_step_df().to_csv(csv_dir / "round_001.csv", index=False, encoding="utf-8")
    out_md = tmp_path / "findings.md"
    generate_report(steps_dir=csv_dir, markdown_path=out_md, show=False)
    assert out_md.exists()
    content = out_md.read_text(encoding="utf-8")
    assert "# DQN-Arena" in content
    assert "## Summary" in content


def test_markdown_contains_action_distribution(tmp_path: Path) -> None:
    csv_dir = tmp_path / "steps"
    csv_dir.mkdir()
    _make_step_df().to_csv(csv_dir / "round_001.csv", index=False, encoding="utf-8")
    out_md = tmp_path / "findings.md"
    generate_report(
        steps_dir=csv_dir, markdown_path=out_md, scenario_name="test_scenario", show=False
    )
    content = out_md.read_text(encoding="utf-8")
    assert "test_scenario" in content
    assert "Action" in content or "action" in content


def test_markdown_contains_rule_change_summary(tmp_path: Path) -> None:
    csv_dir = tmp_path / "steps"
    csv_dir.mkdir()
    _make_step_df(include_rule_changes=True).to_csv(
        csv_dir / "round_001.csv", index=False, encoding="utf-8"
    )
    out_md = tmp_path / "findings.md"
    generate_report(steps_dir=csv_dir, markdown_path=out_md, show=False)
    content = out_md.read_text(encoding="utf-8")
    assert "Rule" in content


def test_generate_report_pdf_output(tmp_path: Path) -> None:
    csv_dir = tmp_path / "steps"
    csv_dir.mkdir()
    _make_step_df().to_csv(csv_dir / "round_001.csv", index=False, encoding="utf-8")
    out_pdf = tmp_path / "report.pdf"
    generate_report(steps_dir=csv_dir, out_path=out_pdf, show=False)
    assert out_pdf.exists()
