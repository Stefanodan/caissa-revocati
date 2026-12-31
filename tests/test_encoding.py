"""Unit and integration tests for Maia-2 encoding, legal action masking, and API parity."""

from __future__ import annotations

from pathlib import Path

import chess
import pandas as pd
import pytest
import torch
import yaml
from maia2 import inference as maia2_inference
from maia2.utils import get_all_possible_moves

from caissa_revocati.encoding import (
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
from caissa_revocati.evaluation.baseline import (
    load_baseline_config,
    load_pretrained_maia2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CONFIG_PATH = REPO_ROOT / "configs" / "baseline.yaml"
TEST_PARQUET_PATH = REPO_ROOT / "data" / "processed" / "test.parquet"


def _load_100_real_positions() -> list[tuple[str, str]]:
    """Load 50 White-to-move and 50 Black-to-move real positions from test.parquet."""
    if not TEST_PARQUET_PATH.is_file():
        raise FileNotFoundError(
            f"Real test dataset required for encoding tests not found: {TEST_PARQUET_PATH}"
        )
    df = pd.read_parquet(TEST_PARQUET_PATH, columns=["fen", "move_uci"])
    is_black = df["fen"].str.split(" ").str[1] == "b"
    white_rows = df.loc[~is_black].head(50)
    black_rows = df.loc[is_black].head(50)
    combined = pd.concat([white_rows, black_rows], ignore_index=True)
    assert len(combined) == 100
    return list(zip(combined["fen"].tolist(), combined["move_uci"].tolist(), strict=True))


def test_move_vocab_and_elo_buckets_match_maia2() -> None:
    move_to_idx, idx_to_move = get_move_vocab()
    official_moves = get_all_possible_moves()

    assert len(move_to_idx) == 1880
    assert len(idx_to_move) == 1880
    assert list(move_to_idx.keys()) == official_moves

    elo_dict = get_elo_dict()
    assert len(elo_dict) == 11
    assert elo_dict[">=2000"] == 10
    assert get_elo_bucket(1000) == 0
    assert get_elo_bucket(1550) == 5
    assert get_elo_bucket(2000) == 10
    assert get_elo_bucket(2700) == 10

    with pytest.raises(ValueError, match="integer"):
        get_elo_bucket(True)


def test_uci_move_round_trip_white_and_black_including_promotions() -> None:
    white_moves = ["e2e4", "g1f3", "e1g1", "e1c1", "a7a8q", "g7h8n", "b7a8r", "e7e8b"]
    black_moves = ["e7e5", "g8f6", "e8g8", "e8c8", "a2a1q", "g2h1n", "b2a1r", "e2e1b"]

    for uci in white_moves:
        idx = encode_move(uci, is_black_turn=False)
        assert decode_move(idx, is_black_turn=False) == uci

    for uci in black_moves:
        idx = encode_move(uci, is_black_turn=True)
        assert decode_move(idx, is_black_turn=True) == uci

    # Vertical mirror symmetry between White and Black turns
    assert encode_move("e7e5", is_black_turn=True) == encode_move("e2e4", is_black_turn=False)
    assert encode_move("a2a1q", is_black_turn=True) == encode_move("a7a8q", is_black_turn=False)


def test_encoding_and_legal_masking_on_100_real_positions() -> None:
    positions = _load_100_real_positions()
    move_to_idx, _ = get_move_vocab()
    elo_dict = get_elo_dict()

    boards_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []
    targets_list: list[int] = []

    for fen, move_uci in positions:
        board_tensor, legal_mask, target_idx, is_black = encode_position(fen, move_uci)

        assert board_tensor.shape == (18, 8, 8)
        assert board_tensor.dtype == torch.float32
        assert legal_mask.shape == (1880,)
        assert legal_mask.dtype == torch.bool

        chess_board = chess.Board(fen)
        assert is_black == (chess_board.turn == chess.BLACK)
        assert int(legal_mask.sum().item()) == len(list(chess_board.legal_moves))
        assert bool(legal_mask[target_idx].item()) is True
        assert decode_move(target_idx, is_black) == move_uci

        # Exact bit-for-bit parity with official maia2.inference.preprocessing
        ref_board, _, _, ref_legal = maia2_inference.preprocessing(
            fen, 2000, 2000, elo_dict, move_to_idx
        )
        assert torch.equal(board_tensor, ref_board)
        assert torch.equal(legal_mask, ref_legal.bool())

        # Round-trip every legal move in the position
        for move in chess_board.legal_moves:
            idx = encode_move(move.uci(), is_black)
            assert bool(legal_mask[idx].item()) is True
            assert decode_move(idx, is_black) == move.uci()

        boards_list.append(board_tensor)
        masks_list.append(legal_mask)
        targets_list.append(target_idx)

    legal_masks = torch.stack(masks_list, dim=0)
    targets = torch.tensor(targets_list, dtype=torch.long)

    # Inject extreme adversarial logits on illegal moves and verify prob == 0.0 across dtypes
    gen = torch.Generator().manual_seed(42)
    base_logits = torch.randn((100, 1880), generator=gen, dtype=torch.float32)
    adversarial_logits = base_logits.clone()
    adversarial_logits[~legal_masks] = 1000.0

    for dtype, atol in (
        (torch.float32, 1e-5),
        (torch.float16, 1e-2),
        (torch.bfloat16, 2e-2),
    ):
        logits_cast = adversarial_logits.to(dtype=dtype)
        probs = masked_move_probabilities(logits_cast, legal_masks)
        log_probs = masked_log_probabilities(logits_cast, legal_masks)

        assert float(probs[~legal_masks].max().item()) == 0.0
        assert torch.allclose(probs.sum(dim=-1), torch.ones(100, dtype=dtype), atol=atol)
        assert bool(torch.isneginf(log_probs[~legal_masks]).all().item())
        target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        assert bool(torch.isfinite(target_log_probs).all().item())


def test_masking_and_encoding_raise_explicit_errors() -> None:
    # Fool's mate (checkmate -> 0 legal moves)
    checkmate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    with pytest.raises(ValueError, match="no legal moves"):
        encode_fen(checkmate_fen)

    # Illegal move in starting position
    with pytest.raises(ValueError, match="not legal"):
        encode_position(chess.STARTING_FEN, "e2e5")

    # Zero legal moves mask rejected
    with pytest.raises(ValueError, match="zero legal moves"):
        mask_illegal_logits(torch.zeros((2, 1880)), torch.zeros((2, 1880), dtype=torch.bool))

    # Shape mismatch rejected
    with pytest.raises(ValueError, match="shape"):
        mask_illegal_logits(torch.zeros((2, 1880)), torch.ones((2, 10), dtype=torch.bool))


def test_pretrained_maia2_output_consistency_with_official_api() -> None:
    cfg = load_baseline_config(BASELINE_CONFIG_PATH)
    model = load_pretrained_maia2(cfg)
    device = next(model.parameters()).device
    prepared = maia2_inference.prepare()

    positions = _load_100_real_positions()
    # 5 White-to-move + 5 Black-to-move real positions
    sample_positions = positions[:5] + positions[50:55]

    elo_self_bucket = get_elo_bucket(cfg.elo_self)
    elo_oppo_bucket = get_elo_bucket(cfg.elo_oppo)

    with torch.no_grad():
        for fen, _ in sample_positions:
            board_tensor, legal_mask, is_black = encode_fen(fen)
            boards = board_tensor.unsqueeze(0).to(device)
            elos_self = torch.tensor([elo_self_bucket], dtype=torch.long, device=device)
            elos_oppo = torch.tensor([elo_oppo_bucket], dtype=torch.long, device=device)

            logits_maia, _, _ = model(boards, elos_self, elos_oppo)
            probs = masked_move_probabilities(logits_maia, legal_mask.unsqueeze(0))[0].cpu()

            # Strict illegal move probability == 0.0 on real pretrained Maia-2 outputs
            assert float(probs[~legal_mask].max().item()) == 0.0
            assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)

            official_probs, _ = maia2_inference.inference_each(
                model, prepared, fen, cfg.elo_self, cfg.elo_oppo
            )

            legal_indices = legal_mask.nonzero(as_tuple=True)[0].tolist()
            our_probs = {
                decode_move(idx, is_black): float(probs[idx].item()) for idx in legal_indices
            }

            assert set(our_probs.keys()) == set(official_probs.keys())
            our_top1 = max(our_probs.items(), key=lambda item: item[1])[0]
            official_top1 = next(iter(official_probs))
            assert our_top1 == official_top1

            for move_uci, official_p in official_probs.items():
                assert abs(round(our_probs[move_uci], 4) - official_p) <= 1e-4


def test_baseline_config_validation(tmp_path: Path) -> None:
    cfg = load_baseline_config(BASELINE_CONFIG_PATH)
    assert cfg.model_type == "rapid"
    assert cfg.elo_self == 2000
    assert cfg.elo_oppo == 2000
    assert cfg.top_k == (1, 3)

    with pytest.raises(FileNotFoundError):
        load_baseline_config(tmp_path / "missing.yaml")

    raw = yaml.safe_load(BASELINE_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["model"]["type"] = "bullet"
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="model.type"):
        load_baseline_config(bad_cfg)
