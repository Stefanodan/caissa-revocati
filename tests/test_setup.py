"""Unit tests for project scaffolding, package imports, and configs/data.yaml validation."""

from __future__ import annotations

import copy
import importlib
import math
from pathlib import Path

import pytest
import yaml

import caissa_revocati
from caissa_revocati.config import DataConfig, load_data_config, validate_data_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CONFIG_PATH = REPO_ROOT / "configs" / "data.yaml"


def _load_raw_data_yaml() -> dict:
    with DATA_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_package_and_subpackages_importable() -> None:
    assert isinstance(caissa_revocati.__version__, str)
    assert caissa_revocati.__version__

    subpackages = [
        "caissa_revocati.config",
        "caissa_revocati.data",
        "caissa_revocati.encoding",
        "caissa_revocati.models",
        "caissa_revocati.training",
        "caissa_revocati.evaluation",
    ]
    for module_name in subpackages:
        module = importlib.import_module(module_name)
        assert module is not None


def test_project_directory_layout_exists() -> None:
    expected_dirs = [
        REPO_ROOT / "configs",
        REPO_ROOT / "notebooks",
        REPO_ROOT / "tests",
        REPO_ROOT / "data" / "raw",
        REPO_ROOT / "data" / "processed",
    ]
    for directory in expected_dirs:
        assert directory.is_dir(), f"Missing expected directory: {directory}"

    assert (REPO_ROOT / ".gitignore").is_file()
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert DATA_CONFIG_PATH.is_file()


def test_data_yaml_schema_and_values() -> None:
    cfg = load_data_config(DATA_CONFIG_PATH)
    assert isinstance(cfg, DataConfig)

    expected_player_ids = {
        "tal": 0,
        "kasparov": 1,
        "fischer": 2,
        "karpov": 3,
        "petrosian": 4,
    }
    assert cfg.num_players == 5
    assert cfg.player_to_id == expected_player_ids
    assert cfg.id_to_player == {idx: name for name, idx in expected_player_ids.items()}

    assert cfg.filtering.min_game_plies == 20
    assert cfg.filtering.extract_ply_min == 16
    assert cfg.filtering.extract_ply_max == 70
    assert cfg.filtering.ignore_pgn_elo is True
    assert cfg.filtering.deduplicate_prefix_keep_longest is True

    assert cfg.split.group_by == "game_id"
    assert math.isclose(cfg.split.train_ratio, 0.8)
    assert math.isclose(cfg.split.val_ratio, 0.1)
    assert math.isclose(cfg.split.test_ratio, 0.1)
    assert math.isclose(
        cfg.split.train_ratio + cfg.split.val_ratio + cfg.split.test_ratio,
        1.0,
    )

    for player in cfg.players.values():
        assert player.year_min < player.year_max
        assert player.pgn_file.endswith(".pgn")


@pytest.mark.parametrize(
    ("player_key", "positive_names", "negative_names"),
    [
        (
            "tal",
            [
                "Tal, Mihail",
                "Tal, Mikhail",
                "Tal, Mikhail N.",
                "Tal, Mihails",
                "Tal, Michail",
                "Tal, M.",
                "Tal, M",
                "Tal, M. N.",
            ],
            [
                "Tal, Baron",
                "Tal, Mark",
                "Tal, A.",
                "Shaked, Tal",
                "Taimanov, Mark",
            ],
        ),
        (
            "kasparov",
            [
                "Kasparov, Garry",
                "Kasparov, Gary",
                "Kasparov, Garri",
                "Kasparov, Garik",
                "Kasparov, Garry K.",
                "Kasparov, G.",
                "Kasparov, G",
                "Kasparov,G",
            ],
            [
                "Kasparov, Sergey",
                "Kasparov, S.",
                "Kasparov, George",
                "Kasparov,Georgy",
                "Kasparov, Garry:Crumiller, Jon",
                "Kasparova, Tatiana",
            ],
        ),
        (
            "fischer",
            [
                "Fischer, Robert James",
                "Fischer, Robert J.",
                "Fischer, Robert",
                "Fischer, Bobby",
                "Fischer, R.",
                "Fischer, R. J.",
                "Fischer, RJ",
                "Fischer, B.",
            ],
            [
                "Fischer, Johannes",
                "Fischer, Rainer",
                "Fischer, Markus",
                "Fischer, R. M.",
                "Fischer, R M",
                "Fischer, Robert M.",
            ],
        ),
        (
            "karpov",
            [
                "Karpov, Anatoly",
                "Karpov, Anatoli",
                "Karpov, Anatolij",
                "Karpov, Anatoliy",
                "Karpov, Anatoly E.",
                "Karpov,Ana",
                "Karpov,An",
                "Karpov, A.",
                "Karpov, A",
            ],
            [
                "Karpov, Anantoly2",
                "Karpov, Alexander",
                "Karpov, Alexey",
                "Karpov, Vadim",
                "Karpova, Elena",
            ],
        ),
        (
            "petrosian",
            [
                "Petrosian, Tigran V",
                "Petrosian, Tigran V.",
                "Petrosian, Tigran Vartanovich",
                "Petrosian, Tigran",
                "Petrosjan, Tigran",
                "Petrosyan, Tigran V.",
                "Petrosian, T.",
                "Petrosian, T",
                "Petrosian, T. V.",
                "Petrosian, TV",
            ],
            [
                "Petrosian, Tigran L",
                "Petrosian, Tigran L.",
                "Petrosian, Tigran Levonovich",
                "Petrosian, Tigran S",
                "Petrosian, Tigran S.",
                "Petrosian, T. L.",
                "Petrosian, T L",
                "Petrosian, TL",
                "Petrosian, Arshak",
                "Petrosian, Davit",
                "Petrosyan, Manuel",
                "Petrosian, A.",
            ],
        ),
    ],
)
def test_player_name_regexes(
    player_key: str,
    positive_names: list[str],
    negative_names: list[str],
) -> None:
    cfg = load_data_config(DATA_CONFIG_PATH)
    player = cfg.players[player_key]

    for name in positive_names:
        assert player.matches_name(name), f"{player_key} regex should match '{name}'"
        for other_key, other_player in cfg.players.items():
            if other_key != player_key:
                assert not other_player.matches_name(name), (
                    f"{other_key} regex must not match {player_key}'s name '{name}'"
                )

    for name in negative_names:
        assert not player.matches_name(name), f"{player_key} regex must reject '{name}'"


def test_petrosian_year_bounds_exclude_tigran_l_petrosian() -> None:
    cfg = load_data_config(DATA_CONFIG_PATH)
    petrosian = cfg.players["petrosian"]

    assert petrosian.year_max == 1984
    assert petrosian.matches_year(1963)
    assert petrosian.matches_year(1984)
    assert not petrosian.matches_year(1985)
    assert not petrosian.matches_year(2008)


def test_load_data_config_missing_and_empty_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_data_config(tmp_path / "does_not_exist.yaml")

    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_data_config(empty_file)


def test_validate_data_config_rejects_invalid_split_group_by() -> None:
    raw = copy.deepcopy(_load_raw_data_yaml())
    raw["split"]["group_by"] = "position_id"
    with pytest.raises(ValueError, match="game_id"):
        validate_data_config(raw)


def test_validate_data_config_rejects_bad_split_sum() -> None:
    raw = copy.deepcopy(_load_raw_data_yaml())
    raw["split"]["test_ratio"] = 0.25
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_data_config(raw)


def test_validate_data_config_rejects_non_contiguous_player_ids() -> None:
    raw = copy.deepcopy(_load_raw_data_yaml())
    raw["players"]["petrosian"]["id"] = 9
    with pytest.raises(ValueError, match="contiguous"):
        validate_data_config(raw)


def test_validate_data_config_rejects_duplicate_player_ids() -> None:
    raw = copy.deepcopy(_load_raw_data_yaml())
    raw["players"]["petrosian"]["id"] = 0
    with pytest.raises(ValueError, match="Duplicate player id"):
        validate_data_config(raw)


def test_validate_data_config_rejects_invalid_regex() -> None:
    raw = copy.deepcopy(_load_raw_data_yaml())
    raw["players"]["tal"]["name_regex"] = "[unclosed"
    with pytest.raises(ValueError, match="Invalid regex"):
        validate_data_config(raw)


def test_validate_data_config_rejects_inverted_bounds() -> None:
    raw_years = copy.deepcopy(_load_raw_data_yaml())
    raw_years["players"]["fischer"]["year_min"] = 2000
    raw_years["players"]["fischer"]["year_max"] = 1990
    with pytest.raises(ValueError, match="year_min"):
        validate_data_config(raw_years)

    raw_plies = copy.deepcopy(_load_raw_data_yaml())
    raw_plies["filtering"]["extract_ply_min"] = 80
    raw_plies["filtering"]["extract_ply_max"] = 70
    with pytest.raises(ValueError, match="extract_ply_min"):
        validate_data_config(raw_plies)


def test_validate_data_config_rejects_bool_as_int() -> None:
    raw = copy.deepcopy(_load_raw_data_yaml())
    raw["seed"] = True
    with pytest.raises(ValueError, match="Expected integer"):
        validate_data_config(raw)
