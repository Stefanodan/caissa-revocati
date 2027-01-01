"""Deterministic player-balanced sampler for multi-style behavioral cloning."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from torch.utils.data import Sampler


class BalancedPlayerSampler(Sampler[int]):
    """Sample dataset indices equally across all players with round-robin interleaving.

    Low-data players (e.g. Fischer) are upsampled by cycling shuffled full passes
    over their indices so every position is visited uniformly, while high-data
    players (e.g. Karpov) are subsampled without replacement within each epoch.
    Shuffled round-robin interleaving guarantees balanced mini-batches as well.
    """

    def __init__(
        self,
        player_ids: Sequence[int] | np.ndarray,
        *,
        samples_per_player: int | None = None,
        seed: int = 42,
    ) -> None:
        ids = np.asarray(player_ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("player_ids must be a non-empty 1D sequence of integers.")

        unique_players = sorted(int(pid) for pid in np.unique(ids))
        self._indices_by_player: dict[int, np.ndarray] = {
            pid: np.flatnonzero(ids == pid) for pid in unique_players
        }
        self._players = unique_players
        self.seed = int(seed)
        self.epoch = 0

        if samples_per_player is None:
            self.samples_per_player = max(ids.size // len(unique_players), 1)
        else:
            if isinstance(samples_per_player, bool) or samples_per_player < 1:
                raise ValueError(
                    f"samples_per_player must be a positive integer, got {samples_per_player}."
                )
            self.samples_per_player = int(samples_per_player)

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch counter to obtain a fresh deterministic permutation."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._players) * self.samples_per_player

    def _draw_for_player(self, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        target = self.samples_per_player
        n = len(indices)
        if target <= n:
            return rng.permutation(indices)[:target]

        chunks: list[np.ndarray] = []
        remaining = target
        while remaining > 0:
            perm = rng.permutation(indices)
            chunks.append(perm[:remaining])
            remaining -= min(remaining, n)
        return np.concatenate(chunks)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        drawn = {
            pid: self._draw_for_player(self._indices_by_player[pid], rng)
            for pid in self._players
        }

        order: list[int] = []
        player_order = list(self._players)
        for step in range(self.samples_per_player):
            rng.shuffle(player_order)
            for pid in player_order:
                order.append(int(drawn[pid][step]))
        return iter(order)
