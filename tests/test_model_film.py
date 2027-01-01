"""Adversarial unit tests for FiLMMaia2Model and BalancedPlayerSampler."""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml
from maia2 import model as maia2_model
from maia2.main import MAIA2Model
from torch.utils.data import DataLoader, TensorDataset

from caissa_revocati.encoding import encode_position, get_elo_bucket, masked_move_probabilities
from caissa_revocati.models import FiLMMaia2Model, load_film_model_config
from caissa_revocati.training import BalancedPlayerSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
FILM_CONFIG_PATH = REPO_ROOT / "configs" / "model_film.yaml"
TRAIN_PARQUET_PATH = REPO_ROOT / "data" / "processed" / "train.parquet"


@pytest.fixture(scope="module")
def pretrained_backbone() -> MAIA2Model:
    """Load the real pretrained Maia-2 rapid backbone once for this test module."""
    cfg = load_film_model_config(FILM_CONFIG_PATH)
    cfg.save_root.mkdir(parents=True, exist_ok=True)
    backbone = maia2_model.from_pretrained(
        type=cfg.model_type,
        device="cpu",
        save_root=str(cfg.save_root),
    )
    backbone.eval()
    return backbone


def _load_real_train_batch(
    num_positions: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load real GM training positions balanced across all 5 players from train.parquet."""
    if not TRAIN_PARQUET_PATH.is_file():
        raise FileNotFoundError(
            f"Real training dataset required for FiLM tests not found: {TRAIN_PARQUET_PATH}"
        )
    df = pd.read_parquet(TRAIN_PARQUET_PATH, columns=["player_id", "fen", "move_uci"])
    per_player = [
        df.loc[df["player_id"] == pid].head(4)
        for pid in range(5)
    ]
    rows = pd.concat(per_player, ignore_index=True).iloc[:num_positions]
    assert len(rows) == num_positions

    boards, masks, targets, player_ids = [], [], [], []
    for row in rows.itertuples(index=False):
        board_t, legal_m, target_idx, _ = encode_position(row.fen, row.move_uci)
        boards.append(board_t)
        masks.append(legal_m)
        targets.append(target_idx)
        player_ids.append(int(row.player_id))

    return (
        torch.stack(boards, dim=0),
        torch.stack(masks, dim=0),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(player_ids, dtype=torch.long),
    )


def test_step0_identity_matches_base_maia2_all_players(
    pretrained_backbone: MAIA2Model,
) -> None:
    cfg = load_film_model_config(FILM_CONFIG_PATH)
    torch.manual_seed(cfg.seed)
    model = FiLMMaia2Model(cfg, backbone=copy.deepcopy(pretrained_backbone))

    boards, legal_masks, _, _ = _load_real_train_batch(num_positions=10)
    bsz = boards.size(0)
    elo_self = torch.full((bsz,), get_elo_bucket(cfg.elo_self), dtype=torch.long)
    elo_oppo = torch.full((bsz,), get_elo_bucket(cfg.elo_oppo), dtype=torch.long)

    with torch.no_grad():
        base_logits, _, _ = pretrained_backbone(boards, elo_self, elo_oppo)

        # Verify exact step-0 identity in BOTH eval() and train() modes for all 5 players
        for training_mode in (False, True):
            model.train(training_mode)
            assert not model.backbone.training

            for pid in range(cfg.num_players):
                pids = torch.full((bsz,), pid, dtype=torch.long)
                film_logits = model(boards, pids)
                assert torch.allclose(film_logits, base_logits, atol=1e-5)

        # Direct player_emb (including linear interpolation Tal <-> Petrosian) matches at step 0
        interp_emb = 0.5 * model.player_embedding.weight[0] + 0.5 * model.player_embedding.weight[4]
        interp_logits = model(boards, player_emb=interp_emb.unsqueeze(0).expand(bsz, -1))
        assert torch.allclose(interp_logits, base_logits, atol=1e-5)

        # Legal action masking enforces strict 0.0 probability on all illegal moves
        masked_logits = model(boards, torch.zeros(bsz, dtype=torch.long), legal_mask=legal_masks)
        probs = torch.softmax(masked_logits, dim=-1)
        assert float(probs[~legal_masks].max().item()) == 0.0
        assert torch.allclose(probs.sum(dim=-1), torch.ones(bsz), atol=1e-5)

    # Validation errors on ambiguous or missing conditioning inputs
    with pytest.raises(ValueError, match="exactly one"):
        model(boards)
    with pytest.raises(ValueError, match="exactly one"):
        model(
            boards,
            torch.zeros(bsz, dtype=torch.long),
            player_emb=torch.zeros(bsz, cfg.player_embed_dim),
        )


@pytest.mark.parametrize("train_policy_head", [False, True])
def test_gradient_isolation_frozen_backbone_and_optional_policy_head(
    pretrained_backbone: MAIA2Model,
    train_policy_head: bool,
) -> None:
    cfg = replace(load_film_model_config(FILM_CONFIG_PATH), train_policy_head=train_policy_head)
    torch.manual_seed(cfg.seed)
    model = FiLMMaia2Model(cfg, backbone=copy.deepcopy(pretrained_backbone))
    model.train()

    boards, legal_masks, targets, player_ids = _load_real_train_batch(num_positions=10)

    def _is_trainable_expected(name: str) -> bool:
        if name.startswith(("player_embedding.", "block_films.", "final_film.")):
            return True
        return train_policy_head and name.startswith("backbone.fc_1.")

    frozen_snapshots: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if _is_trainable_expected(name):
            assert param.requires_grad, f"Expected '{name}' to be trainable"
        else:
            assert not param.requires_grad, f"Expected '{name}' to be frozen"
            frozen_snapshots[name] = param.detach().clone()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
    )

    # Step 0 backward: FiLM projections (and fc_1 if enabled) receive non-zero grads immediately
    logits = model(boards, player_ids, legal_mask=legal_masks)
    loss = F.cross_entropy(logits, targets)
    loss.backward()

    for name, param in model.named_parameters():
        if not _is_trainable_expected(name):
            assert param.grad is None, f"Frozen parameter '{name}' received a gradient"
        elif name.startswith(("block_films.", "final_film.")) or (
            train_policy_head and name.startswith("backbone.fc_1.")
        ):
            assert param.grad is not None, f"Trainable parameter '{name}' missing gradient"
            assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad on '{name}'"
        elif name == "player_embedding.weight":
            assert param.grad is not None

    # After 1 optimizer step, FiLM projections move off zero so player_embedding gets non-zero grad
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    logits_step1 = model(boards, player_ids, legal_mask=legal_masks)
    loss_step1 = F.cross_entropy(logits_step1, targets)
    loss_step1.backward()

    assert model.player_embedding.weight.grad is not None
    assert float(model.player_embedding.weight.grad.abs().sum().item()) > 0.0

    for name, param in model.named_parameters():
        if not _is_trainable_expected(name):
            assert not param.requires_grad
            assert param.grad is None
            assert torch.equal(param.detach(), frozen_snapshots[name])


def test_overfit_one_batch_16_real_positions(pretrained_backbone: MAIA2Model) -> None:
    cfg = load_film_model_config(FILM_CONFIG_PATH)
    assert cfg.train_policy_head is False

    torch.manual_seed(cfg.seed)
    model = FiLMMaia2Model(cfg, backbone=copy.deepcopy(pretrained_backbone))
    model.train()

    boards, legal_masks, targets, player_ids = _load_real_train_batch(num_positions=16)
    frozen_fc1_before = model.backbone.fc_1.weight.detach().clone()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
    )

    losses: list[float] = []
    initial_acc = 0.0
    final_acc = 0.0

    for step in range(50):
        optimizer.zero_grad(set_to_none=True)
        logits = model(boards, player_ids, legal_mask=legal_masks)
        loss = F.cross_entropy(logits, targets)
        loss_val = float(loss.item())
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss_val}"
        losses.append(loss_val)

        acc = float((logits.argmax(dim=-1) == targets).float().mean().item())
        if step == 0:
            initial_acc = acc

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logits = model(boards, player_ids, legal_mask=legal_masks)
        final_loss = float(F.cross_entropy(final_logits, targets).item())
        final_acc = float((final_logits.argmax(dim=-1) == targets).float().mean().item())
        final_probs = masked_move_probabilities(final_logits, legal_masks)

    initial_loss = losses[0]
    print(
        f"\n[overfit-one-batch] initial_loss={initial_loss:.4f} (acc={initial_acc:.2%}) -> "
        f"final_loss={final_loss:.4f} (acc={final_acc:.2%})"
    )

    assert final_loss < initial_loss * 0.25
    assert final_acc >= 0.90
    assert final_acc > initial_acc
    assert float(final_probs[~legal_masks].max().item()) == 0.0
    assert torch.equal(model.backbone.fc_1.weight.detach(), frozen_fc1_before)


def test_balanced_player_sampler_balances_imbalanced_players_and_batches() -> None:
    # Mirror real dataset imbalance: Fischer (161) vs Karpov (670)
    raw_counts = {0: 419, 1: 399, 2: 161, 3: 670, 4: 315}
    player_ids = np.concatenate(
        [np.full(count, pid, dtype=np.int64) for pid, count in raw_counts.items()]
    )

    sampler_a = BalancedPlayerSampler(player_ids, samples_per_player=100, seed=42)
    sampler_b = BalancedPlayerSampler(player_ids, samples_per_player=100, seed=42)

    indices_a = list(sampler_a)
    indices_b = list(sampler_b)
    assert indices_a == indices_b
    assert len(indices_a) == len(sampler_a) == 500

    # Exact 20% share per player over the epoch
    epoch_counts = Counter(int(player_ids[i]) for i in indices_a)
    assert epoch_counts == {0: 100, 1: 100, 2: 100, 3: 100, 4: 100}

    # Every mini-batch of size 25 has exactly 5 examples per player
    dataset = TensorDataset(torch.from_numpy(player_ids))
    loader = DataLoader(dataset, batch_size=25, sampler=sampler_a)
    for (batch_pids,) in loader:
        batch_counts = Counter(batch_pids.tolist())
        assert batch_counts == {0: 5, 1: 5, 2: 5, 3: 5, 4: 5}

    # Advancing epoch changes the permutation deterministically
    sampler_a.set_epoch(1)
    assert list(sampler_a) != indices_a

    # Default samples_per_player matches dataset size // num_players
    default_sampler = BalancedPlayerSampler(player_ids, seed=42)
    assert default_sampler.samples_per_player == len(player_ids) // 5

    with pytest.raises(ValueError, match="non-empty"):
        BalancedPlayerSampler([])
    with pytest.raises(ValueError, match="positive integer"):
        BalancedPlayerSampler(player_ids, samples_per_player=0)


def test_film_model_config_validation(tmp_path: Path) -> None:
    cfg = load_film_model_config(FILM_CONFIG_PATH)
    assert cfg.model_type == "rapid"
    assert cfg.num_players == 5
    assert cfg.player_embed_dim == 64
    assert cfg.num_film_blocks == 2
    assert cfg.train_policy_head is False

    with pytest.raises(FileNotFoundError):
        load_film_model_config(tmp_path / "missing.yaml")

    raw = yaml.safe_load(FILM_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["model"]["num_film_blocks"] = 0
    bad_cfg = tmp_path / "bad_film.yaml"
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="num_film_blocks"):
        load_film_model_config(bad_cfg)
