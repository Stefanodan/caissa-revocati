"""PGN ingestion, UCI deduplication, game-grouped stratified split, and EDA CLI."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np
import pandas as pd

from caissa_revocati.config import DataConfig, SplitConfig, load_data_config

POSITION_COLUMNS = ("game_id", "player_id", "year", "ply", "fen", "move_uci")
SPLIT_NAMES = ("train", "val", "test")
_YEAR_RE = re.compile(r"^(\d{4})(?:\.|$)")


@dataclass(frozen=True)
class ParsedGame:
    """Normalized chess game parsed from PGN before position extraction."""

    moves_uci: tuple[str, ...]
    year: int
    white_player_id: int | None
    black_player_id: int | None
    source_file: str
    game_id: str = ""


def parse_year(date_header: str) -> int | None:
    """Extract a 4-digit year from a PGN Date tag (handles e.g. '1973.??.??')."""
    match = _YEAR_RE.match(date_header.strip())
    return int(match.group(1)) if match else None


def match_player(player_name: str, year: int, cfg: DataConfig) -> int | None:
    """Return the matched target player_id (regex + year bounds), or None."""
    for player in cfg.players.values():
        if player.matches_name(player_name) and player.matches_year(year):
            return player.id
    return None


def _read_pgn_text(pgn_path: Path) -> str:
    """Read PGN bytes as UTF-8, falling back to latin-1 for legacy encodings."""
    raw = pgn_path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def read_pgn_file(pgn_path: Path, cfg: DataConfig) -> tuple[list[ParsedGame], dict[str, int]]:
    """Parse one PGN file into valid games and drop statistics (ignoring Elo tags)."""
    if not pgn_path.is_file():
        raise FileNotFoundError(f"Raw PGN file not found: {pgn_path}")

    stats = {
        "raw_games": 0,
        "kept_pre_dedup": 0,
        "dropped_parse_errors": 0,
        "dropped_nonstandard_start": 0,
        "dropped_invalid_date": 0,
        "dropped_no_target_player": 0,
        "dropped_short_games": 0,
    }
    games: list[ParsedGame] = []
    stream = io.StringIO(_read_pgn_text(pgn_path))

    while (game := chess.pgn.read_game(stream)) is not None:
        stats["raw_games"] += 1

        if game.errors:
            stats["dropped_parse_errors"] += 1
            continue

        if game.board().fen() != chess.STARTING_FEN:
            stats["dropped_nonstandard_start"] += 1
            continue

        year = parse_year(game.headers.get("Date", ""))
        if year is None:
            stats["dropped_invalid_date"] += 1
            continue

        white_id = match_player(game.headers.get("White", ""), year, cfg)
        black_id = match_player(game.headers.get("Black", ""), year, cfg)
        if (white_id is None and black_id is None) or (white_id == black_id):
            stats["dropped_no_target_player"] += 1
            continue

        moves_uci = tuple(move.uci() for move in game.mainline_moves())
        if len(moves_uci) < cfg.filtering.min_game_plies:
            stats["dropped_short_games"] += 1
            continue

        games.append(
            ParsedGame(
                moves_uci=moves_uci,
                year=year,
                white_player_id=white_id,
                black_player_id=black_id,
                source_file=pgn_path.name,
            )
        )
        stats["kept_pre_dedup"] += 1

    return games, stats


def load_all_games(cfg: DataConfig) -> tuple[list[ParsedGame], dict[str, Any]]:
    """Parse all configured player PGN files and aggregate ingestion statistics."""
    all_games: list[ParsedGame] = []
    per_file: dict[str, Any] = {}
    totals = {
        "raw_games": 0,
        "kept_pre_dedup": 0,
        "dropped_parse_errors": 0,
        "dropped_nonstandard_start": 0,
        "dropped_invalid_date": 0,
        "dropped_no_target_player": 0,
        "dropped_short_games": 0,
    }

    for player_key, player in cfg.players.items():
        pgn_path = cfg.paths.raw_dir / player.pgn_file
        file_games, file_stats = read_pgn_file(pgn_path, cfg)
        all_games.extend(file_games)
        per_file[player_key] = {"pgn_file": player.pgn_file, **file_stats}
        for stat_key in totals:
            totals[stat_key] += file_stats[stat_key]

    return all_games, {"per_file": per_file, "totals": totals}


def _make_game_id(moves_uci: tuple[str, ...]) -> str:
    """Compute a deterministic game_id from a canonical UCI move sequence."""
    return hashlib.sha1(" ".join(moves_uci).encode("ascii")).hexdigest()


def _matched_player_count(game: ParsedGame) -> int:
    return int(game.white_player_id is not None) + int(game.black_player_id is not None)


def deduplicate_games(
    games: list[ParsedGame],
    *,
    remove_prefixes: bool = True,
) -> tuple[list[ParsedGame], dict[str, int]]:
    """Deduplicate games by canonical UCI sequence, keeping the longest on prefixes.

    Sorting tuples lexicographically ensures that any sequence is a prefix of a
    later sequence if and only if it is a prefix of its immediate successor.
    """
    ordered = sorted(
        games,
        key=lambda g: (g.moves_uci, _matched_player_count(g), g.source_file, g.year),
    )

    kept: list[ParsedGame] = []
    exact_removed = 0
    prefix_removed = 0

    for idx, current in enumerate(ordered):
        if idx + 1 < len(ordered):
            nxt = ordered[idx + 1]
            if current.moves_uci == nxt.moves_uci:
                # Preserve player attribution if either copy matched a color the other missed.
                ordered[idx + 1] = replace(
                    nxt,
                    white_player_id=(
                        nxt.white_player_id
                        if nxt.white_player_id is not None
                        else current.white_player_id
                    ),
                    black_player_id=(
                        nxt.black_player_id
                        if nxt.black_player_id is not None
                        else current.black_player_id
                    ),
                )
                exact_removed += 1
                continue

            if (
                remove_prefixes
                and len(current.moves_uci) < len(nxt.moves_uci)
                and nxt.moves_uci[: len(current.moves_uci)] == current.moves_uci
            ):
                prefix_removed += 1
                continue

        kept.append(replace(current, game_id=_make_game_id(current.moves_uci)))

    head_to_head = sum(
        1 for g in kept if g.white_player_id is not None and g.black_player_id is not None
    )
    stats = {
        "games_before_dedup": len(games),
        "exact_duplicates_removed": exact_removed,
        "prefix_duplicates_removed": prefix_removed,
        "unique_games": len(kept),
        "head_to_head_games": head_to_head,
    }
    return kept, stats


def extract_positions(games: list[ParsedGame], cfg: DataConfig) -> pd.DataFrame:
    """Extract target-player turns in [extract_ply_min, extract_ply_max]."""
    ply_min = cfg.filtering.extract_ply_min
    ply_max = cfg.filtering.extract_ply_max
    rows: list[tuple[str, int, int, int, str, str]] = []

    for game in games:
        board = chess.Board()
        for ply, move_uci in enumerate(game.moves_uci):
            if ply > ply_max:
                break

            player_id = (
                game.white_player_id if board.turn == chess.WHITE else game.black_player_id
            )
            if ply >= ply_min and player_id is not None:
                rows.append((game.game_id, player_id, game.year, ply, board.fen(), move_uci))

            board.push_uci(move_uci)

    if not rows:
        return pd.DataFrame(
            {
                "game_id": pd.Series(dtype="string"),
                "player_id": pd.Series(dtype="int32"),
                "year": pd.Series(dtype="int32"),
                "ply": pd.Series(dtype="int32"),
                "fen": pd.Series(dtype="string"),
                "move_uci": pd.Series(dtype="string"),
            }
        )

    df = pd.DataFrame(rows, columns=POSITION_COLUMNS)
    return df.astype({"player_id": "int32", "year": "int32", "ply": "int32"})


def split_positions_by_game_id(
    positions: pd.DataFrame,
    split_cfg: SplitConfig,
) -> dict[str, pd.DataFrame]:
    """Split positions strictly grouped by game_id and stratified by player_id.

    Head-to-head games containing two target GMs form their own strata so all
    positions from a game stay in one split while keeping player ratios balanced.
    """
    if positions.empty:
        return {name: positions.copy() for name in SPLIT_NAMES}

    game_strata: dict[tuple[int, ...], list[str]] = {}
    for game_id, group in positions.groupby(split_cfg.group_by, sort=True):
        stratum = tuple(sorted(int(pid) for pid in group["player_id"].unique()))
        game_strata.setdefault(stratum, []).append(str(game_id))

    rng = np.random.default_rng(split_cfg.seed)
    ordered_game_ids: list[str] = []
    for stratum in sorted(game_strata):
        ids = game_strata[stratum]
        rng.shuffle(ids)
        ordered_game_ids.extend(ids)

    ratios = {
        "train": split_cfg.train_ratio,
        "val": split_cfg.val_ratio,
        "test": split_cfg.test_ratio,
    }
    counts = dict.fromkeys(SPLIT_NAMES, 0)
    game_to_split: dict[str, str] = {}

    for step, game_id in enumerate(ordered_game_ids, start=1):
        chosen = max(SPLIT_NAMES, key=lambda name: step * ratios[name] - counts[name])
        game_to_split[game_id] = chosen
        counts[chosen] += 1

    split_labels = positions[split_cfg.group_by].map(game_to_split)
    splits = {
        name: positions.loc[split_labels == name].reset_index(drop=True)
        for name in SPLIT_NAMES
    }

    # Explicit anti-leakage assertion across all split pairs.
    split_game_sets = {name: set(df["game_id"].unique()) for name, df in splits.items()}
    if not (
        split_game_sets["train"].isdisjoint(split_game_sets["val"])
        and split_game_sets["train"].isdisjoint(split_game_sets["test"])
        and split_game_sets["val"].isdisjoint(split_game_sets["test"])
    ):
        raise RuntimeError("Data leakage detected: overlapping game_id across splits.")

    return splits


def build_eda_summary(
    cfg: DataConfig,
    ingestion_stats: dict[str, Any],
    dedup_stats: dict[str, int],
    positions: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Assemble a JSON-serializable EDA and anti-leakage audit report."""
    split_game_sets = {name: set(df["game_id"].unique()) for name, df in splits.items()}

    positions_per_player: dict[str, dict[str, int]] = {}
    games_per_player: dict[str, dict[str, int]] = {}
    for player_key, player in cfg.players.items():
        pos_counts = {
            name: int((splits[name]["player_id"] == player.id).sum()) for name in SPLIT_NAMES
        }
        game_counts = {
            name: int(splits[name].loc[splits[name]["player_id"] == player.id, "game_id"].nunique())
            for name in SPLIT_NAMES
        }
        positions_per_player[player_key] = {"total": sum(pos_counts.values()), **pos_counts}
        games_per_player[player_key] = {"total": sum(game_counts.values()), **game_counts}

    return {
        "config": {
            "min_game_plies": cfg.filtering.min_game_plies,
            "extract_ply_min": cfg.filtering.extract_ply_min,
            "extract_ply_max": cfg.filtering.extract_ply_max,
            "ignore_pgn_elo": cfg.filtering.ignore_pgn_elo,
            "deduplicate_prefix_keep_longest": cfg.filtering.deduplicate_prefix_keep_longest,
            "split_group_by": cfg.split.group_by,
            "split_ratios": {
                "train": cfg.split.train_ratio,
                "val": cfg.split.val_ratio,
                "test": cfg.split.test_ratio,
            },
            "split_seed": cfg.split.seed,
        },
        "ingestion": ingestion_stats,
        "deduplication": {
            **dedup_stats,
            "unique_games_with_positions": int(positions["game_id"].nunique()),
        },
        "splits": {
            "total_positions": int(len(positions)),
            "games_per_split": {name: len(split_game_sets[name]) for name in SPLIT_NAMES},
            "positions_per_split": {name: int(len(splits[name])) for name in SPLIT_NAMES},
            "cross_split_game_id_overlap": {
                "train_val": len(split_game_sets["train"] & split_game_sets["val"]),
                "train_test": len(split_game_sets["train"] & split_game_sets["test"]),
                "val_test": len(split_game_sets["val"] & split_game_sets["test"]),
            },
            "positions_per_player": positions_per_player,
            "games_per_player": games_per_player,
        },
    }


def build_dataset(cfg: DataConfig) -> dict[str, Any]:
    """Run the full data pipeline and save train/val/test Parquet files + EDA JSON."""
    raw_games, ingestion_stats = load_all_games(cfg)
    unique_games, dedup_stats = deduplicate_games(
        raw_games,
        remove_prefixes=cfg.filtering.deduplicate_prefix_keep_longest,
    )
    positions = extract_positions(unique_games, cfg)
    splits = split_positions_by_game_id(positions, cfg.split)
    summary = build_eda_summary(cfg, ingestion_stats, dedup_stats, positions, splits)

    out_dir = cfg.paths.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        splits[name].to_parquet(out_dir / f"{name}.parquet", index=False)

    summary_path = out_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: python -m caissa_revocati.data.build_dataset --config ..."""
    parser = argparse.ArgumentParser(
        description="Build deduplicated, leak-free Parquet datasets from raw GM PGN files."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to data YAML configuration (e.g. configs/data.yaml).",
    )
    args = parser.parse_args(argv)

    cfg = load_data_config(args.config)
    summary = build_dataset(cfg)
    print(
        f"Done: {summary['deduplication']['unique_games']} unique games -> "
        f"{summary['splits']['total_positions']} positions "
        f"(train={summary['splits']['positions_per_split']['train']}, "
        f"val={summary['splits']['positions_per_split']['val']}, "
        f"test={summary['splits']['positions_per_split']['test']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
