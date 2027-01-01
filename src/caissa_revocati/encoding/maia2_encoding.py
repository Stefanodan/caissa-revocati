"""Board/move encoding and strict legal action masking aligned with maia2."""

from __future__ import annotations

from functools import lru_cache

import chess
import torch
from maia2.utils import (
    board_to_tensor,
    create_elo_dict,
    get_all_possible_moves,
    map_to_category,
    mirror_move,
)


@lru_cache(maxsize=1)
def get_move_vocab() -> tuple[dict[str, int], dict[int, str]]:
    """Return Maia-2's canonical (move_to_idx, idx_to_move) dictionaries (1880 moves)."""
    all_moves = get_all_possible_moves()
    move_to_idx = {move: idx for idx, move in enumerate(all_moves)}
    idx_to_move = {idx: move for idx, move in enumerate(all_moves)}
    return move_to_idx, idx_to_move


@lru_cache(maxsize=1)
def get_elo_dict() -> dict[str, int]:
    """Return Maia-2's Elo bucket dictionary (11 buckets: <1100 .. >=2000)."""
    return create_elo_dict()


def get_elo_bucket(elo: int) -> int:
    """Map an integer Elo rating to its Maia-2 bucket index (0..10)."""
    if isinstance(elo, bool) or not isinstance(elo, int):
        raise ValueError(f"Expected integer Elo, got {type(elo).__name__}.")
    return int(map_to_category(elo, get_elo_dict()))


def canonicalize_board(fen: str) -> tuple[chess.Board, bool]:
    """Parse FEN into Maia-2's canonical White-to-move orientation.

    When Black is to move, Maia-2 mirrors the board vertically and swaps colors
    so the active player is always White moving up the board (rank 1 -> 8).
    """
    board = chess.Board(fen)
    if board.turn == chess.BLACK:
        return board.mirror(), True
    return board, False


def encode_move(move_uci: str, is_black_turn: bool) -> int:
    """Convert a UCI move in the original FEN frame to its Maia-2 vocabulary index."""
    move_to_idx, _ = get_move_vocab()
    canonical_uci = mirror_move(move_uci) if is_black_turn else move_uci
    if canonical_uci not in move_to_idx:
        raise KeyError(f"Move '{move_uci}' (canonical '{canonical_uci}') not in Maia-2 vocabulary.")
    return move_to_idx[canonical_uci]


def decode_move(move_idx: int, is_black_turn: bool) -> str:
    """Convert a Maia-2 move index back to a UCI move in the original FEN frame."""
    _, idx_to_move = get_move_vocab()
    if move_idx not in idx_to_move:
        raise KeyError(f"Move index {move_idx} out of Maia-2 vocabulary bounds.")
    canonical_uci = idx_to_move[move_idx]
    return mirror_move(canonical_uci) if is_black_turn else canonical_uci


def build_legal_mask(canonical_board: chess.Board) -> torch.Tensor:
    """Build a boolean legal action mask of shape (vocab_size,) for a canonical board."""
    move_to_idx, _ = get_move_vocab()
    legal_indices = [move_to_idx[move.uci()] for move in canonical_board.legal_moves]
    if not legal_indices:
        raise ValueError(
            f"Position has no legal moves (terminal board): {canonical_board.fen()}"
        )
    mask = torch.zeros(len(move_to_idx), dtype=torch.bool)
    mask[torch.tensor(legal_indices, dtype=torch.long)] = True
    return mask


def encode_fen(fen: str) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Convert a FEN string into (board_tensor[18,8,8], legal_mask[1880], is_black_turn)."""
    canonical_board, is_black_turn = canonicalize_board(fen)
    board_tensor = board_to_tensor(canonical_board)
    legal_mask = build_legal_mask(canonical_board)
    return board_tensor, legal_mask, is_black_turn


def encode_position(fen: str, move_uci: str) -> tuple[torch.Tensor, torch.Tensor, int, bool]:
    """Encode a (fen, move_uci) pair and verify the target move is legal."""
    board_tensor, legal_mask, is_black_turn = encode_fen(fen)
    target_idx = encode_move(move_uci, is_black_turn)
    if not bool(legal_mask[target_idx].item()):
        raise ValueError(f"Move '{move_uci}' is not legal in position '{fen}'.")
    return board_tensor, legal_mask, target_idx, is_black_turn


def mask_illegal_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Set illegal move logits to -inf before softmax/log_softmax."""
    if logits.shape != legal_mask.shape:
        raise ValueError(
            f"Logits shape {tuple(logits.shape)} does not match legal_mask shape "
            f"{tuple(legal_mask.shape)}."
        )
    mask = legal_mask.to(device=logits.device, dtype=torch.bool)
    if not bool(mask.any(dim=-1).all().item()):
        raise ValueError("Cannot mask logits for a position with zero legal moves.")
    return logits.masked_fill(~mask, float("-inf"))


def masked_move_probabilities(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Apply strict legal action masking and return move probabilities (0.0 on illegal moves)."""
    return torch.softmax(mask_illegal_logits(logits, legal_mask), dim=-1)


def masked_log_probabilities(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Apply strict legal action masking and return log-probabilities for NLL/loss."""
    return torch.log_softmax(mask_illegal_logits(logits, legal_mask), dim=-1)
