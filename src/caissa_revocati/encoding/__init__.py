"""Board state encoding, move vocabulary, and legal action masking aligned with maia2."""

from caissa_revocati.encoding.maia2_encoding import (
    build_legal_mask,
    canonicalize_board,
    decode_move,
    encode_fen,
    encode_move,
    encode_position,
    get_elo_bucket,
    get_elo_dict,
    get_move_vocab,
    mask_illegal_logits,
    masked_log_probabilities,
    masked_move_probabilities,
)

__all__ = [
    "build_legal_mask",
    "canonicalize_board",
    "decode_move",
    "encode_fen",
    "encode_move",
    "encode_position",
    "get_elo_bucket",
    "get_elo_dict",
    "get_move_vocab",
    "mask_illegal_logits",
    "masked_log_probabilities",
    "masked_move_probabilities",
]
