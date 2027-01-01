"""Frozen pretrained Maia-2 backbone with learnable Player Embeddings and FiLM conditioning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from maia2 import model as maia2_model
from maia2.main import MAIA2Model
from torch import nn

from caissa_revocati.encoding import get_elo_bucket, mask_illegal_logits

VALID_MODEL_TYPES = ("rapid", "blitz")


@dataclass(frozen=True)
class FiLMModelConfig:
    """Validated configuration parsed from configs/model_film.yaml."""

    seed: int
    model_type: str
    device: str
    save_root: Path
    elo_self: int
    elo_oppo: int
    num_players: int
    player_embed_dim: int
    num_film_blocks: int
    film_after_last_ln: bool
    train_policy_head: bool


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for '{name}', got {type(value).__name__}.")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected boolean for '{name}', got {type(value).__name__}.")
    return value


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for '{name}'.")
    return value


def load_film_model_config(path: str | Path) -> FiLMModelConfig:
    """Load and strictly validate configs/model_film.yaml."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"FiLM model configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, Mapping):
        raise ValueError(f"FiLM model configuration must be a YAML mapping: {cfg_path}")
    if "seed" not in raw or "model" not in raw or not isinstance(raw["model"], Mapping):
        raise ValueError(f"Expected top-level 'seed' and 'model' mapping in {cfg_path}.")

    model_cfg = raw["model"]
    model_type = _require_str(model_cfg.get("type"), "model.type")
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(
            f"'model.type' must be one of {VALID_MODEL_TYPES}, got '{model_type}'."
        )

    num_players = _require_int(model_cfg.get("num_players"), "model.num_players")
    player_embed_dim = _require_int(model_cfg.get("player_embed_dim"), "model.player_embed_dim")
    num_film_blocks = _require_int(model_cfg.get("num_film_blocks"), "model.num_film_blocks")
    if num_players < 1:
        raise ValueError(f"'model.num_players' must be >= 1, got {num_players}.")
    if player_embed_dim < 1:
        raise ValueError(f"'model.player_embed_dim' must be >= 1, got {player_embed_dim}.")
    if num_film_blocks < 1:
        raise ValueError(f"'model.num_film_blocks' must be >= 1, got {num_film_blocks}.")

    return FiLMModelConfig(
        seed=_require_int(raw["seed"], "seed"),
        model_type=model_type,
        device=_require_str(model_cfg.get("device"), "model.device"),
        save_root=Path(_require_str(model_cfg.get("save_root"), "model.save_root")),
        elo_self=_require_int(model_cfg.get("elo_self"), "model.elo_self"),
        elo_oppo=_require_int(model_cfg.get("elo_oppo"), "model.elo_oppo"),
        num_players=num_players,
        player_embed_dim=player_embed_dim,
        num_film_blocks=num_film_blocks,
        film_after_last_ln=_require_bool(
            model_cfg.get("film_after_last_ln"), "model.film_after_last_ln"
        ),
        train_policy_head=_require_bool(
            model_cfg.get("train_policy_head"), "model.train_policy_head"
        ),
    )


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation (gamma * h + beta) initialized as exact identity.

    The linear projection is zero-initialized so at step 0:
      delta_gamma == 0 -> gamma == 1.0, beta == 0.0.
    """

    def __init__(self, cond_dim: int, feature_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * feature_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        delta_gamma, beta = self.proj(cond).chunk(2, dim=-1)
        gamma = 1.0 + delta_gamma
        if h.ndim == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return gamma * h + beta


class FiLMMaia2Model(nn.Module):
    """Frozen pretrained MAIA2Model conditioned via Player Embeddings and FiLM layers.

    Architectural hook points in MAIA2Model:
      - Final `num_film_blocks` residual blocks of `backbone.transformer.elo_layers`
        (each outputting token representations of shape (B, vit_length=8, dim_vit=1024)).
      - Optionally right after `backbone.last_ln` (shape (B, dim_vit=1024)),
        directly before the policy head `backbone.fc_1` (1024 -> 1880).
    """

    def __init__(
        self,
        cfg: FiLMModelConfig,
        *,
        backbone: MAIA2Model | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        if backbone is None:
            cfg.save_root.mkdir(parents=True, exist_ok=True)
            backbone = maia2_model.from_pretrained(
                type=cfg.model_type,
                device=cfg.device,
                save_root=str(cfg.save_root),
            )
        elif not isinstance(backbone, MAIA2Model):
            raise TypeError(
                f"Expected a pretrained MAIA2Model backbone, got {type(backbone).__name__}."
            )

        self.backbone = backbone
        total_vit_blocks = len(self.backbone.transformer.elo_layers)
        if cfg.num_film_blocks > total_vit_blocks:
            raise ValueError(
                f"Requested num_film_blocks={cfg.num_film_blocks}, but MAIA2Model only has "
                f"{total_vit_blocks} Transformer blocks."
            )

        # Freeze 100% of the pretrained backbone; optionally unfreeze only policy head fc_1.
        for param in self.backbone.parameters():
            param.requires_grad = False
        if cfg.train_policy_head:
            for param in self.backbone.fc_1.parameters():
                param.requires_grad = True
        self.backbone.eval()

        feature_dim = int(self.backbone.cfg.dim_vit)
        backbone_device = next(self.backbone.parameters()).device

        self.player_embedding = nn.Embedding(cfg.num_players, cfg.player_embed_dim)
        self.block_films = nn.ModuleList(
            [FiLMLayer(cfg.player_embed_dim, feature_dim) for _ in range(cfg.num_film_blocks)]
        )
        self.final_film: FiLMLayer | None = (
            FiLMLayer(cfg.player_embed_dim, feature_dim) if cfg.film_after_last_ln else None
        )

        self.player_embedding.to(backbone_device)
        self.block_films.to(backbone_device)
        if self.final_film is not None:
            self.final_film.to(backbone_device)

        self.elo_self_bucket = get_elo_bucket(cfg.elo_self)
        self.elo_oppo_bucket = get_elo_bucket(cfg.elo_oppo)
        self._film_start_idx = total_vit_blocks - cfg.num_film_blocks

    def train(self, mode: bool = True) -> FiLMMaia2Model:
        """Keep frozen Maia-2 backbone permanently in eval() (protecting BN and Dropout)."""
        super().train(mode)
        self.backbone.eval()
        return self

    def _resolve_player_embedding(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        player_ids: torch.Tensor | None,
        player_emb: torch.Tensor | None,
    ) -> torch.Tensor:
        if (player_ids is None) == (player_emb is None):
            raise ValueError("Provide exactly one of 'player_ids' or 'player_emb'.")

        if player_ids is not None:
            if player_ids.ndim != 1 or player_ids.size(0) != batch_size:
                raise ValueError(
                    f"Expected player_ids of shape ({batch_size},), got {tuple(player_ids.shape)}."
                )
            return self.player_embedding(player_ids.to(device=device, dtype=torch.long))

        assert player_emb is not None
        expected_shape = (batch_size, self.cfg.player_embed_dim)
        if tuple(player_emb.shape) != expected_shape:
            raise ValueError(
                f"Expected player_emb of shape {expected_shape}, got {tuple(player_emb.shape)}."
            )
        return player_emb.to(device=device, dtype=dtype)

    def forward(
        self,
        boards: torch.Tensor,
        player_ids: torch.Tensor | None = None,
        *,
        player_emb: torch.Tensor | None = None,
        legal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning policy logits of shape (B, 1880), masked if legal_mask given."""
        if boards.ndim != 4:
            raise ValueError(f"Expected boards of shape (B, 18, 8, 8), got {tuple(boards.shape)}.")

        batch_size = boards.size(0)
        device = next(self.backbone.parameters()).device
        boards = boards.to(device=device)
        cond = self._resolve_player_embedding(
            batch_size, device, boards.dtype, player_ids, player_emb
        )

        # Frozen CNN + patch embedding + Elo embedding (no trainable parameters upstream).
        with torch.no_grad():
            reshaped = boards.view(batch_size, self.backbone.cfg.input_channels, 8, 8)
            embs = self.backbone.chess_cnn(reshaped)
            embs = embs.view(batch_size, embs.size(1), 8 * 8)
            x = self.backbone.to_patch_embedding(embs)
            x = x + self.backbone.pos_embedding
            x = self.backbone.dropout(x)

            elos_self = torch.full(
                (batch_size,), self.elo_self_bucket, dtype=torch.long, device=device
            )
            elos_oppo = torch.full(
                (batch_size,), self.elo_oppo_bucket, dtype=torch.long, device=device
            )
            elos_emb = torch.cat(
                (
                    self.backbone.elo_embedding(elos_self),
                    self.backbone.elo_embedding(elos_oppo),
                ),
                dim=1,
            )

        for block_idx, (attn, ff) in enumerate(self.backbone.transformer.elo_layers):
            x = attn(x, elos_emb) + x
            x = ff(x) + x
            if block_idx >= self._film_start_idx:
                film_layer = self.block_films[block_idx - self._film_start_idx]
                x = film_layer(x, cond)

        x = self.backbone.transformer.norm(x).mean(dim=1)
        x = self.backbone.last_ln(x)
        if self.final_film is not None:
            x = self.final_film(x, cond)

        logits = self.backbone.fc_1(x)
        if legal_mask is not None:
            logits = mask_illegal_logits(logits, legal_mask)
        return logits

    def parameter_counts(self) -> dict[str, int]:
        """Return counts of trainable, frozen, and total parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}
