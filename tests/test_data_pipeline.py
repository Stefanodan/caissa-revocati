"""Unit tests for the PGN data pipeline, deduplication, and anti-leakage splitting."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import chess
import chess.pgn
import pandas as pd
import pytest
import yaml

from caissa_revocati.config import DataConfig, load_data_config
from caissa_revocati.data.build_dataset import (
    POSITION_COLUMNS,
    ParsedGame,
    deduplicate_games,
    extract_positions,
    main,
    parse_year,
    read_pgn_file,
    split_positions_by_game_id,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CONFIG_PATH = REPO_ROOT / "configs" / "data.yaml"


def _make_legal_uci_game(num_plies: int, seed_index: int = 0) -> list[str]:
    """Generate a deterministic legal chess move sequence of length `num_plies`."""
    rng = random.Random(seed_index)
    for attempt in range(50):
        board = chess.Board()
        moves: list[str] = []
        for _ in range(num_plies):
            legal = sorted(board.legal_moves, key=lambda m: m.uci())
            if not legal:
                break
            non_terminal = [
                m for m in legal if not _is_terminal_after(board, m)
            ]
            pool = non_terminal if non_terminal else legal
            move = rng.choice(pool)
            moves.append(move.uci())
            board.push(move)
        if len(moves) == num_plies:
            return moves
        rng.seed(seed_index * 1000 + attempt + 1)
    raise AssertionError(f"Failed to build {num_plies}-ply legal game for seed {seed_index}")


def _is_terminal_after(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    ended = board.is_game_over()
    board.pop()
    return ended


def _uci_to_pgn_text(
    white: str,
    black: str,
    date: str,
    moves_uci: list[str],
    *,
    result: str = "1/2-1/2",
    white_elo: str | None = None,
    black_elo: str | None = None,
) -> str:
    """Format a synthetic chess game as valid PGN text."""
    game = chess.pgn.Game()
    game.headers["Event"] = "Test Event"
    game.headers["Site"] = "Test Site"
    game.headers["Date"] = date
    game.headers["Round"] = "1"
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["Result"] = result
    if white_elo is not None:
        game.headers["WhiteElo"] = white_elo
    if black_elo is not None:
        game.headers["BlackElo"] = black_elo

    node = game
    for uci in moves_uci:
        node = node.add_variation(chess.Move.from_uci(uci))

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


def _write_temp_config(tmp_path: Path) -> tuple[Path, DataConfig]:
    """Create a temporary configs/data.yaml pointing to tmp_path/raw and tmp_path/processed."""
    raw_cfg = yaml.safe_load(DATA_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg_copy = copy.deepcopy(raw_cfg)
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    cfg_copy["paths"]["raw_dir"] = str(raw_dir)
    cfg_copy["paths"]["processed_dir"] = str(processed_dir)
    cfg_copy["paths"]["games_metadata"] = str(processed_dir / "games.parquet")
    cfg_copy["paths"]["positions_dataset"] = str(processed_dir / "positions.parquet")

    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_copy), encoding="utf-8")
    return cfg_path, load_data_config(cfg_path)


def test_parse_year_handles_complete_incomplete_and_invalid_dates() -> None:
    assert parse_year("1973.08.15") == 1973
    assert parse_year("1973.??.??") == 1973
    assert parse_year("1973.08.??") == 1973
    assert parse_year("1973") == 1973
    assert parse_year("????.??.??") is None
    assert parse_year("197?.??.??") is None
    assert parse_year("") is None
    assert parse_year("?") is None


def test_read_pgn_handles_spelling_variants_incomplete_dates_homonyms_and_latin1(
    tmp_path: Path,
) -> None:
    cfg = load_data_config(DATA_CONFIG_PATH)
    moves = _make_legal_uci_game(24, seed_index=1)

    pgn_blocks = [
        # Valid spelling variants + incomplete dates + bogus Elo headers (must be ignored)
        _uci_to_pgn_text(
            "Tal, Mihail", "Müller, Hans", "1973.??.??", moves, white_elo="?", black_elo="9999"
        ),
        _uci_to_pgn_text("Kasparov,G", "Opponent, A", "1995.??.??", moves),
        _uci_to_pgn_text("Karpov,Ana", "Opponent, B", "2003.04.07", moves),
        _uci_to_pgn_text("Karpov,An", "Opponent, C", "2000.01.09", moves),
        _uci_to_pgn_text("Petrosian, Tigran V", "Opponent, D", "1963.??.??", moves),
        # Invalid date
        _uci_to_pgn_text("Tal, Mihail", "Opponent, E", "????.??.??", moves),
        # Homonyms, out-of-bounds years, and consultation game (must all be dropped)
        _uci_to_pgn_text("Petrosian, Tigran L", "Opponent, F", "2008.05.01", moves),
        _uci_to_pgn_text("Petrosian, Tigran", "Opponent, G", "2008.05.01", moves),
        _uci_to_pgn_text("Kasparov,Georgy", "Opponent, H", "2013.01.15", moves),
        _uci_to_pgn_text("Kasparov, Garry:Crumiller, Jon", "Short, Nigel", "2010.09.08", moves),
        _uci_to_pgn_text("Karpov, Anantoly2", "Malakhatko, Vadim", "1997.??.??", moves),
    ]
    pgn_path = tmp_path / "mixed_latin1.pgn"
    pgn_path.write_bytes("\n\n".join(pgn_blocks).encode("latin-1"))

    games, stats = read_pgn_file(pgn_path, cfg)

    assert stats["raw_games"] == 11
    assert stats["kept_pre_dedup"] == 5
    assert stats["dropped_invalid_date"] == 1
    assert stats["dropped_no_target_player"] == 5
    assert [g.white_player_id for g in games] == [0, 1, 3, 3, 4]
    assert [g.year for g in games] == [1973, 1995, 2003, 2000, 1963]


def test_forfeit_and_short_games_filtered(tmp_path: Path) -> None:
    cfg = load_data_config(DATA_CONFIG_PATH)

    pgn_blocks = [
        _uci_to_pgn_text("Fischer, Robert James", "Spassky, Boris", "1972.07.13", [], result="0-1"),
        _uci_to_pgn_text(
            "Tal, Mihail", "Opponent, A", "1970.??.??", _make_legal_uci_game(1, 0), result="1-0"
        ),
        _uci_to_pgn_text(
            "Tal, Mihail", "Opponent, B", "1970.??.??", _make_legal_uci_game(19, 1)
        ),
        _uci_to_pgn_text(
            "Tal, Mihail", "Opponent, C", "1970.??.??", _make_legal_uci_game(20, 2)
        ),
    ]
    pgn_path = tmp_path / "forfeits.pgn"
    pgn_path.write_text("\n\n".join(pgn_blocks), encoding="utf-8")

    games, stats = read_pgn_file(pgn_path, cfg)

    assert stats["raw_games"] == 4
    assert stats["dropped_short_games"] == 3
    assert stats["kept_pre_dedup"] == 1
    assert len(games) == 1
    assert len(games[0].moves_uci) == 20


def test_missing_pgn_raises_explicit_error(tmp_path: Path) -> None:
    cfg = load_data_config(DATA_CONFIG_PATH)
    with pytest.raises(FileNotFoundError):
        read_pgn_file(tmp_path / "nonexistent.pgn", cfg)


def test_deduplication_exact_cross_file_and_prefix_keeps_longest() -> None:
    # Base 40-ply game and two truncated prefixes of it (20 plies and 30 plies)
    long_moves = tuple(_make_legal_uci_game(40, seed_index=3))
    mid_prefix = long_moves[:30]
    short_prefix = long_moves[:20]

    # Distinct second continuation sharing the exact same 20-ply opening
    board = chess.Board()
    for uci in short_prefix:
        board.push_uci(uci)
    alt_legal = sorted(board.legal_moves, key=lambda m: m.uci())
    alt_move = next(m.uci() for m in alt_legal if m.uci() != long_moves[20])
    alt_branch = short_prefix + (alt_move,)

    # Exact cross-file duplicate of a head-to-head Tal vs Petrosian game
    h2h_moves = tuple(_make_legal_uci_game(28, seed_index=9))

    games = [
        ParsedGame(short_prefix, 1975, 0, None, "Tal.pgn"),
        ParsedGame(mid_prefix, 1975, 0, None, "Tal.pgn"),
        ParsedGame(long_moves, 1975, 0, None, "Tal.pgn"),
        ParsedGame(alt_branch, 1976, 2, None, "Fischer.pgn"),
        ParsedGame(h2h_moves, 1962, 0, None, "Tal.pgn"),
        ParsedGame(h2h_moves, 1962, None, 4, "Petrosian.pgn"),
    ]

    unique_games, stats = deduplicate_games(games, remove_prefixes=True)

    assert stats["games_before_dedup"] == 6
    assert stats["exact_duplicates_removed"] == 1
    assert stats["prefix_duplicates_removed"] == 2
    assert stats["unique_games"] == 3
    assert stats["head_to_head_games"] == 1

    kept_sequences = {g.moves_uci for g in unique_games}
    assert kept_sequences == {long_moves, alt_branch, h2h_moves}

    # Head-to-head duplicate merged both players onto the single surviving game_id
    h2h_game = next(g for g in unique_games if g.moves_uci == h2h_moves)
    assert h2h_game.white_player_id == 0
    assert h2h_game.black_player_id == 4
    assert h2h_game.game_id


def test_extract_positions_bounds_legality_and_head_to_head() -> None:
    cfg = load_data_config(DATA_CONFIG_PATH)
    moves_80 = tuple(_make_legal_uci_game(80, seed_index=5))

    single_game = ParsedGame(moves_80, 1960, 0, None, "Tal.pgn", game_id="g_single")
    h2h_game = ParsedGame(moves_80, 1962, 0, 4, "Tal.pgn", game_id="g_h2h")

    df = extract_positions([single_game, h2h_game], cfg)

    assert tuple(df.columns) == POSITION_COLUMNS
    assert df["ply"].min() == cfg.filtering.extract_ply_min
    assert df["ply"].max() == cfg.filtering.extract_ply_max

    # Single-GM game (Tal = White): only even plies 16, 18, ..., 70 -> 28 positions
    single_df = df[df["game_id"] == "g_single"]
    assert len(single_df) == 28
    assert set(single_df["player_id"].unique()) == {0}
    assert all(ply % 2 == 0 for ply in single_df["ply"])

    # Head-to-head game: both White (28 plies) and Black (27 plies) share one game_id
    h2h_df = df[df["game_id"] == "g_h2h"]
    assert len(h2h_df) == 55
    assert set(h2h_df["player_id"].unique()) == {0, 4}
    assert int((h2h_df["player_id"] == 0).sum()) == 28
    assert int((h2h_df["player_id"] == 4).sum()) == 27

    # Every extracted FEN/ply/move_uci is strictly valid and legal
    for row in df.itertuples(index=False):
        board = chess.Board(row.fen)
        assert board.ply() == row.ply
        assert chess.Move.from_uci(row.move_uci) in board.legal_moves


def test_end_to_end_cli_and_zero_game_id_leakage(tmp_path: Path) -> None:
    cfg_path, cfg = _write_temp_config(tmp_path)
    raw_dir = cfg.paths.raw_dir

    player_headers = {
        "tal": ("Tal, Mihail", 1970),
        "kasparov": ("Kasparov,G", 1995),
        "fischer": ("Fischer, Robert James", 1971),
        "karpov": ("Karpov,Ana", 2002),
        "petrosian": ("Petrosian, Tigran V", 1966),
    }

    per_file_pgns: dict[str, list[str]] = {k: [] for k in cfg.players}
    seed_counter = 0

    # 10 distinct games per player (50 single-GM games)
    for key, (header_name, year) in player_headers.items():
        for i in range(10):
            moves = _make_legal_uci_game(30, seed_index=seed_counter)
            seed_counter += 1
            date = f"{year}.??.??" if i % 2 == 0 else f"{year}.06.15"
            per_file_pgns[key].append(_uci_to_pgn_text(header_name, f"Opp, {i}", date, moves))

    # Add 10 cross-file head-to-head games (Tal vs Petrosian), duplicated in BOTH files
    h2h_expected_games = 10
    for i in range(h2h_expected_games):
        moves = _make_legal_uci_game(32, seed_index=seed_counter)
        seed_counter += 1
        pgn_text = _uci_to_pgn_text(
            "Tal, Mihail", "Petrosian, Tigran V", "1964.??.??", moves
        )
        per_file_pgns["tal"].append(pgn_text)
        per_file_pgns["petrosian"].append(pgn_text)

        # Also inject a truncated 22-ply prefix duplicate of the first h2h game
        if i == 0:
            per_file_pgns["tal"].append(
                _uci_to_pgn_text("Tal, Mihail", "Petrosian, Tigran V", "1964.??.??", moves[:22])
            )

    # Inject a 1-move forfeit and a homonym
    per_file_pgns["fischer"].append(
        _uci_to_pgn_text("Fischer, Robert James", "Spassky, Boris", "1972.07.13", ["e2e4"])
    )
    per_file_pgns["petrosian"].append(
        _uci_to_pgn_text(
            "Petrosian, Tigran L", "Opponent, X", "2008.05.01", _make_legal_uci_game(24, 999)
        )
    )

    for key, player in cfg.players.items():
        (raw_dir / player.pgn_file).write_text("\n\n".join(per_file_pgns[key]), encoding="utf-8")

    exit_code = main(["--config", str(cfg_path)])
    assert exit_code == 0

    out_dir = cfg.paths.processed_dir
    train_df = pd.read_parquet(out_dir / "train.parquet")
    val_df = pd.read_parquet(out_dir / "val.parquet")
    test_df = pd.read_parquet(out_dir / "test.parquet")
    summary = json.loads((out_dir / "eda_summary.json").read_text(encoding="utf-8"))

    for df in (train_df, val_df, test_df):
        assert tuple(df.columns) == POSITION_COLUMNS

    train_ids = set(train_df["game_id"].unique())
    val_ids = set(val_df["game_id"].unique())
    test_ids = set(test_df["game_id"].unique())

    # Strict zero game_id leakage across splits (including all head-to-head games)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Exact game counts: 50 single-GM + 10 unique h2h = 60 games -> 48 train / 6 val / 6 test
    assert summary["deduplication"]["exact_duplicates_removed"] == h2h_expected_games
    assert summary["deduplication"]["prefix_duplicates_removed"] == 1
    assert summary["deduplication"]["unique_games"] == 60
    assert summary["deduplication"]["head_to_head_games"] == h2h_expected_games
    assert summary["ingestion"]["totals"]["dropped_short_games"] == 1
    assert summary["ingestion"]["totals"]["dropped_no_target_player"] == 1
    assert summary["splits"]["games_per_split"] == {"train": 48, "val": 6, "test": 6}
    assert summary["splits"]["cross_split_game_id_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    # Every player appears in train, val, and test (stratified)
    for player_key in cfg.players:
        counts = summary["splits"]["games_per_player"][player_key]
        assert counts["train"] > 0
        assert counts["val"] > 0
        assert counts["test"] > 0

    # Deterministic repeatability check on split_positions_by_game_id
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    resplit = split_positions_by_game_id(combined, cfg.split)
    assert set(resplit["train"]["game_id"]) == train_ids
    assert set(resplit["val"]["game_id"]) == val_ids
    assert set(resplit["test"]["game_id"]) == test_ids
