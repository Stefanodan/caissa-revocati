"""Configuration loading and strict schema validation for Caissa Revocati."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SPLIT_GROUP_BY = "game_id"


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem paths for raw and processed datasets."""

    raw_dir: Path
    processed_dir: Path
    games_metadata: Path
    positions_dataset: Path


@dataclass(frozen=True)
class PlayerConfig:
    """Metadata, name matching regex, and career year bounds for a Grandmaster."""

    key: str
    id: int
    display_name: str
    pgn_file: str
    name_regex: str
    year_min: int
    year_max: int
    compiled_regex: re.Pattern[str]

    def matches_name(self, player_name: str) -> bool:
        """Return True if a PGN player header matches this Grandmaster."""
        return self.compiled_regex.search(player_name.strip()) is not None

    def matches_year(self, year: int) -> bool:
        """Return True if a game year falls within this Grandmaster's career bounds."""
        return self.year_min <= year <= self.year_max


@dataclass(frozen=True)
class FilteringConfig:
    """Game filtering, ply extraction bounds, and deduplication settings."""

    min_game_plies: int
    extract_ply_min: int
    extract_ply_max: int
    ignore_pgn_elo: bool
    deduplicate_prefix_keep_longest: bool


@dataclass(frozen=True)
class SplitConfig:
    """Group-based dataset split specification (grouped by game_id)."""

    group_by: str
    train_ratio: float
    val_ratio: float
    test_ratio: float
    seed: int


@dataclass(frozen=True)
class DataConfig:
    """Validated data pipeline configuration parsed from configs/data.yaml."""

    seed: int
    paths: PathsConfig
    players: dict[str, PlayerConfig]
    filtering: FilteringConfig
    split: SplitConfig

    @property
    def num_players(self) -> int:
        return len(self.players)

    @property
    def player_to_id(self) -> dict[str, int]:
        return {key: player.id for key, player in self.players.items()}

    @property
    def id_to_player(self) -> dict[int, str]:
        return {player.id: key for key, player in self.players.items()}


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected mapping for '{field_name}', got {type(value).__name__}.")
    return value


def _require_key(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{key}' in '{context}'.")
    return mapping[key]


def _require_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for '{field_name}'.")
    return value


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for '{field_name}', got {type(value).__name__}.")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected boolean for '{field_name}', got {type(value).__name__}.")
    return value


def _require_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected number for '{field_name}', got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected finite number for '{field_name}'.")
    return result


def _parse_paths(raw_paths: Any) -> PathsConfig:
    mapping = _require_mapping(raw_paths, "paths")
    return PathsConfig(
        raw_dir=Path(_require_str(_require_key(mapping, "raw_dir", "paths"), "paths.raw_dir")),
        processed_dir=Path(
            _require_str(_require_key(mapping, "processed_dir", "paths"), "paths.processed_dir")
        ),
        games_metadata=Path(
            _require_str(
                _require_key(mapping, "games_metadata", "paths"), "paths.games_metadata"
            )
        ),
        positions_dataset=Path(
            _require_str(
                _require_key(mapping, "positions_dataset", "paths"), "paths.positions_dataset"
            )
        ),
    )


def _parse_players(raw_players: Any) -> dict[str, PlayerConfig]:
    mapping = _require_mapping(raw_players, "players")
    if not mapping:
        raise ValueError("'players' must define at least one player.")

    players: dict[str, PlayerConfig] = {}
    seen_ids: set[int] = set()

    for raw_key, raw_entry in mapping.items():
        key = _require_str(raw_key, "players.<key>")
        entry = _require_mapping(raw_entry, f"players.{key}")

        player_id = _require_int(_require_key(entry, "id", f"players.{key}"), f"players.{key}.id")
        if player_id < 0:
            raise ValueError(f"'players.{key}.id' must be non-negative, got {player_id}.")
        if player_id in seen_ids:
            raise ValueError(f"Duplicate player id {player_id} found for '{key}'.")
        seen_ids.add(player_id)

        display_name = _require_str(
            _require_key(entry, "display_name", f"players.{key}"), f"players.{key}.display_name"
        )
        pgn_file = _require_str(
            _require_key(entry, "pgn_file", f"players.{key}"), f"players.{key}.pgn_file"
        )
        if not pgn_file.lower().endswith(".pgn"):
            raise ValueError(f"'players.{key}.pgn_file' must end with '.pgn', got '{pgn_file}'.")

        name_regex = _require_str(
            _require_key(entry, "name_regex", f"players.{key}"), f"players.{key}.name_regex"
        )
        try:
            compiled_regex = re.compile(name_regex)
        except re.error as exc:
            raise ValueError(f"Invalid regex for 'players.{key}.name_regex': {exc}") from exc

        year_min = _require_int(
            _require_key(entry, "year_min", f"players.{key}"), f"players.{key}.year_min"
        )
        year_max = _require_int(
            _require_key(entry, "year_max", f"players.{key}"), f"players.{key}.year_max"
        )
        if year_min > year_max:
            raise ValueError(
                f"'players.{key}' has year_min ({year_min}) > year_max ({year_max})."
            )

        players[key] = PlayerConfig(
            key=key,
            id=player_id,
            display_name=display_name,
            pgn_file=pgn_file,
            name_regex=name_regex,
            year_min=year_min,
            year_max=year_max,
            compiled_regex=compiled_regex,
        )

    expected_ids = list(range(len(players)))
    if sorted(seen_ids) != expected_ids:
        raise ValueError(
            f"Player IDs must be contiguous 0..{len(players) - 1}, got {sorted(seen_ids)}."
        )

    return players


def _parse_filtering(raw_filtering: Any) -> FilteringConfig:
    mapping = _require_mapping(raw_filtering, "filtering")
    min_game_plies = _require_int(
        _require_key(mapping, "min_game_plies", "filtering"), "filtering.min_game_plies"
    )
    extract_ply_min = _require_int(
        _require_key(mapping, "extract_ply_min", "filtering"), "filtering.extract_ply_min"
    )
    extract_ply_max = _require_int(
        _require_key(mapping, "extract_ply_max", "filtering"), "filtering.extract_ply_max"
    )
    ignore_pgn_elo = _require_bool(
        _require_key(mapping, "ignore_pgn_elo", "filtering"), "filtering.ignore_pgn_elo"
    )
    deduplicate_prefix_keep_longest = _require_bool(
        _require_key(mapping, "deduplicate_prefix_keep_longest", "filtering"),
        "filtering.deduplicate_prefix_keep_longest",
    )

    if min_game_plies < 1:
        raise ValueError(f"'filtering.min_game_plies' must be >= 1, got {min_game_plies}.")
    if extract_ply_min < 0:
        raise ValueError(f"'filtering.extract_ply_min' must be >= 0, got {extract_ply_min}.")
    if extract_ply_min > extract_ply_max:
        raise ValueError(
            f"'filtering.extract_ply_min' ({extract_ply_min}) cannot exceed "
            f"'filtering.extract_ply_max' ({extract_ply_max})."
        )

    return FilteringConfig(
        min_game_plies=min_game_plies,
        extract_ply_min=extract_ply_min,
        extract_ply_max=extract_ply_max,
        ignore_pgn_elo=ignore_pgn_elo,
        deduplicate_prefix_keep_longest=deduplicate_prefix_keep_longest,
    )


def _parse_split(raw_split: Any) -> SplitConfig:
    mapping = _require_mapping(raw_split, "split")
    group_by = _require_str(_require_key(mapping, "group_by", "split"), "split.group_by")
    if group_by != REQUIRED_SPLIT_GROUP_BY:
        raise ValueError(
            f"'split.group_by' must be '{REQUIRED_SPLIT_GROUP_BY}' to prevent data leakage, "
            f"got '{group_by}'."
        )

    train_ratio = _require_float(
        _require_key(mapping, "train_ratio", "split"), "split.train_ratio"
    )
    val_ratio = _require_float(_require_key(mapping, "val_ratio", "split"), "split.val_ratio")
    test_ratio = _require_float(_require_key(mapping, "test_ratio", "split"), "split.test_ratio")
    seed = _require_int(_require_key(mapping, "seed", "split"), "split.seed")

    for name, ratio in (
        ("train_ratio", train_ratio),
        ("val_ratio", val_ratio),
        ("test_ratio", test_ratio),
    ):
        if not (0.0 < ratio < 1.0):
            raise ValueError(f"'split.{name}' must be strictly between 0 and 1, got {ratio}.")

    total = train_ratio + val_ratio + test_ratio
    if not math.isclose(total, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total} "
            f"(train={train_ratio}, val={val_ratio}, test={test_ratio})."
        )

    return SplitConfig(
        group_by=group_by,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )


def validate_data_config(raw: Mapping[str, Any]) -> DataConfig:
    """Validate a raw parsed YAML mapping and return a structured DataConfig."""
    root = _require_mapping(raw, "root")
    seed = _require_int(_require_key(root, "seed", "root"), "seed")
    paths = _parse_paths(_require_key(root, "paths", "root"))
    players = _parse_players(_require_key(root, "players", "root"))
    filtering = _parse_filtering(_require_key(root, "filtering", "root"))
    split = _parse_split(_require_key(root, "split", "root"))

    return DataConfig(
        seed=seed,
        paths=paths,
        players=players,
        filtering=filtering,
        split=split,
    )


def load_data_config(path: str | Path) -> DataConfig:
    """Load and validate a data YAML configuration file from disk."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Data configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        raise ValueError(f"Data configuration file is empty: {config_path}")

    return validate_data_config(raw)
