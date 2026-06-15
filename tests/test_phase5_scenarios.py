"""Phase 5 — tests for scenario YAML files.

Verifies that each scenario file exists, parses as valid YAML, merges
cleanly with application.yaml, and encodes the game-design intent
(e.g., Hunger has more agents, Resource War has scarcer food).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from train import _build_game_config, _deep_merge, _load_yaml

_ROOT = Path(__file__).parent.parent
_BASE_CONFIG = _ROOT / "application.yaml"

SCENARIOS = ["equal_start", "resource_war", "dictator", "hunger"]


def _base_cfg_dict() -> dict:
    return _load_yaml(_BASE_CONFIG) if _BASE_CONFIG.is_file() else {}


def _merged(scenario: str) -> dict:
    path = _ROOT / f"application.{scenario}.yaml"
    return _deep_merge(_base_cfg_dict(), _load_yaml(path))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenario_yaml_exists(scenario: str) -> None:
    assert (_ROOT / f"application.{scenario}.yaml").is_file()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenario_yaml_is_valid_yaml(scenario: str) -> None:
    path = _ROOT / f"application.{scenario}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenario_builds_valid_game_config(scenario: str) -> None:
    cfg = _build_game_config(_merged(scenario))
    assert cfg.n_agents >= 2
    assert cfg.grid_height >= 5
    assert cfg.grid_width >= 5
    assert cfg.food_spawn_rate >= 0
    assert cfg.max_steps > 0
    assert cfg.start_energy > 0


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenario_has_dedicated_checkpoint_dir(scenario: str) -> None:
    data = _load_yaml(_ROOT / f"application.{scenario}.yaml")
    training = data.get("training", {})
    ckpt = training.get("checkpoint_dir", "")
    assert ckpt, "scenario must define training.checkpoint_dir"
    assert scenario in str(ckpt), (
        f"checkpoint_dir '{ckpt}' should contain the scenario name so runs "
        "don't overwrite each other"
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenario_has_dedicated_metrics_path(scenario: str) -> None:
    data = _load_yaml(_ROOT / f"application.{scenario}.yaml")
    training = data.get("training", {})
    metrics = training.get("metrics_path", "")
    assert metrics, "scenario must define training.metrics_path"
    assert scenario in str(metrics)


def test_hunger_has_more_agents_than_baseline() -> None:
    base_cfg = _build_game_config(_base_cfg_dict())
    hunger_cfg = _build_game_config(_merged("hunger"))
    assert hunger_cfg.n_agents > base_cfg.n_agents, (
        "Hunger Games needs more agents than the baseline to create pressure"
    )


def test_hunger_has_harsher_survival_tax() -> None:
    base_cfg = _build_game_config(_base_cfg_dict())
    hunger_cfg = _build_game_config(_merged("hunger"))
    assert hunger_cfg.survival_tax < base_cfg.survival_tax, (
        "Hunger survival_tax must be more negative than baseline"
    )


def test_resource_war_has_scarcer_food() -> None:
    base_cfg = _build_game_config(_base_cfg_dict())
    rw_cfg = _build_game_config(_merged("resource_war"))
    assert rw_cfg.food_spawn_rate < base_cfg.food_spawn_rate, (
        "Resource War food_spawn_rate must be lower than baseline"
    )


def test_dictator_has_lower_propose_threshold() -> None:
    base_cfg = _build_game_config(_base_cfg_dict())
    dict_cfg = _build_game_config(_merged("dictator"))
    assert dict_cfg.propose_threshold < base_cfg.propose_threshold, (
        "Dictator propose_threshold must be lower than baseline to enable "
        "frequent rule proposals"
    )


def test_all_scenarios_have_different_seeds() -> None:
    seeds = set()
    for scenario in SCENARIOS:
        cfg = _build_game_config(_merged(scenario))
        seeds.add(cfg.seed)
    assert len(seeds) == len(SCENARIOS), (
        "Each scenario should use a unique seed for reproducible, independent runs"
    )
