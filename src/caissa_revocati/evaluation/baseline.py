"""Zero-shot Maia-2 baseline evaluation CLI on test.parquet."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from maia2 import model as maia2_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from caissa_revocati.config import DataConfig, load_data_config
from caissa_revocati.encoding import (
    encode_position,
    get_elo_bucket,
    get_elo_dict,
    masked_log_probabilities,
)

VALID_MODEL_TYPES = ("rapid", "blitz")
REQUIRED_TEST_COLUMNS = ("player_id", "fen", "move_uci")


@dataclass(frozen=True)
class BaselineConfig:
    """Validated configuration parsed from configs/baseline.yaml."""

    seed: int
    model_type: str
    device: str
    save_root: Path
    elo_self: int
    elo_oppo: int
    data_config: Path
    test_parquet: Path
    output_json: Path
    batch_size: int
    num_workers: int
    top_k: tuple[int, ...]


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for '{name}', got {type(value).__name__}.")
    return value


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for '{name}'.")
    return value


def load_baseline_config(path: str | Path) -> BaselineConfig:
    """Load and strictly validate configs/baseline.yaml."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Baseline configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, Mapping):
        raise ValueError(f"Baseline configuration must be a YAML mapping: {cfg_path}")

    for section in ("seed", "model", "evaluation"):
        if section not in raw:
            raise ValueError(f"Missing required top-level key '{section}' in {cfg_path}.")

    model_cfg = raw["model"]
    eval_cfg = raw["evaluation"]
    if not isinstance(model_cfg, Mapping) or not isinstance(eval_cfg, Mapping):
        raise ValueError("'model' and 'evaluation' sections must be YAML mappings.")

    model_type = _require_str(model_cfg.get("type"), "model.type")
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(
            f"'model.type' must be one of {VALID_MODEL_TYPES}, got '{model_type}'."
        )

    batch_size = _require_int(eval_cfg.get("batch_size"), "evaluation.batch_size")
    if batch_size < 1:
        raise ValueError(f"'evaluation.batch_size' must be >= 1, got {batch_size}.")

    num_workers = _require_int(eval_cfg.get("num_workers"), "evaluation.num_workers")
    if num_workers < 0:
        raise ValueError(f"'evaluation.num_workers' must be >= 0, got {num_workers}.")

    raw_top_k = eval_cfg.get("top_k")
    if not isinstance(raw_top_k, list) or not raw_top_k:
        raise ValueError("'evaluation.top_k' must be a non-empty list of positive integers.")
    top_k = tuple(sorted({_require_int(k, "evaluation.top_k[]") for k in raw_top_k}))
    if top_k[0] < 1:
        raise ValueError(f"All values in 'evaluation.top_k' must be >= 1, got {top_k}.")

    return BaselineConfig(
        seed=_require_int(raw["seed"], "seed"),
        model_type=model_type,
        device=_require_str(model_cfg.get("device"), "model.device"),
        save_root=Path(_require_str(model_cfg.get("save_root"), "model.save_root")),
        elo_self=_require_int(model_cfg.get("elo_self"), "model.elo_self"),
        elo_oppo=_require_int(model_cfg.get("elo_oppo"), "model.elo_oppo"),
        data_config=Path(_require_str(eval_cfg.get("data_config"), "evaluation.data_config")),
        test_parquet=Path(_require_str(eval_cfg.get("test_parquet"), "evaluation.test_parquet")),
        output_json=Path(_require_str(eval_cfg.get("output_json"), "evaluation.output_json")),
        batch_size=batch_size,
        num_workers=num_workers,
        top_k=top_k,
    )


class PositionDataset(Dataset):
    """Thin PyTorch Dataset encoding (fen, move_uci, player_id) rows for Maia-2."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._rows = list(
            zip(
                frame["fen"].tolist(),
                frame["move_uci"].tolist(),
                frame["player_id"].astype(int).tolist(),
                strict=True,
            )
        )

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        fen, move_uci, player_id = self._rows[index]
        board_tensor, legal_mask, target_idx, _ = encode_position(fen, move_uci)
        return board_tensor, legal_mask, target_idx, player_id


def load_pretrained_maia2(cfg: BaselineConfig) -> torch.nn.Module:
    """Load real pretrained Maia-2 weights (raises explicitly on any failure)."""
    cfg.save_root.mkdir(parents=True, exist_ok=True)
    model = maia2_model.from_pretrained(
        type=cfg.model_type,
        device=cfg.device,
        save_root=str(cfg.save_root),
    )
    model.eval()
    return model


def _finalize_metrics(stats: dict[str, float], top_k: tuple[int, ...]) -> dict[str, Any]:
    count = int(stats["count"])
    if count == 0:
        return {
            "num_positions": 0,
            **{f"top{k}_accuracy": None for k in top_k},
            "nll": None,
        }
    return {
        "num_positions": count,
        **{f"top{k}_accuracy": round(stats[f"top{k}_correct"] / count, 6) for k in top_k},
        "nll": round(stats["nll_sum"] / count, 6),
    }


def evaluate_zero_shot(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    cfg: BaselineConfig,
    data_cfg: DataConfig,
    *,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Compute overall and per-player Top-k accuracy and NLL with strict legal masking."""
    missing_cols = [col for col in REQUIRED_TEST_COLUMNS if col not in frame.columns]
    if missing_cols:
        raise ValueError(f"Test dataset is missing required columns: {missing_cols}")
    if frame.empty:
        raise ValueError("Test dataset is empty.")

    total_test_rows = len(frame)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError(f"--max-samples must be >= 1, got {max_samples}.")
        if max_samples < total_test_rows:
            frame = frame.sample(n=max_samples, random_state=cfg.seed).reset_index(drop=True)

    device = next(model.parameters()).device
    elo_self_bucket = get_elo_bucket(cfg.elo_self)
    elo_oppo_bucket = get_elo_bucket(cfg.elo_oppo)
    elo_labels = {idx: label for label, idx in get_elo_dict().items()}

    loader = DataLoader(
        PositionDataset(frame),
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
    )

    def _empty_bucket() -> dict[str, float]:
        return {"count": 0.0, "nll_sum": 0.0, **{f"top{k}_correct": 0.0 for k in cfg.top_k}}

    overall_stats = _empty_bucket()
    per_player_stats = {player.id: _empty_bucket() for player in data_cfg.players.values()}
    max_k = max(cfg.top_k)

    model.eval()
    with torch.no_grad():
        for boards, legal_masks, targets, player_ids in tqdm(
            loader, desc="Maia-2 zero-shot eval", unit="batch"
        ):
            bsz = boards.size(0)
            boards = boards.to(device)
            legal_masks = legal_masks.to(device)
            targets = targets.to(device=device, dtype=torch.long)
            elos_self = torch.full((bsz,), elo_self_bucket, dtype=torch.long, device=device)
            elos_oppo = torch.full((bsz,), elo_oppo_bucket, dtype=torch.long, device=device)

            logits_maia, _, _ = model(boards, elos_self, elos_oppo)
            log_probs = masked_log_probabilities(logits_maia, legal_masks)

            sample_nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            if not bool(torch.isfinite(sample_nll).all().item()):
                raise RuntimeError("Non-finite NLL encountered during baseline evaluation.")

            topk_indices = log_probs.topk(k=max_k, dim=-1).indices
            topk_hits = {
                k: (topk_indices[:, :k] == targets.unsqueeze(-1)).any(dim=-1).cpu()
                for k in cfg.top_k
            }
            sample_nll_cpu = sample_nll.cpu()

            overall_stats["count"] += bsz
            overall_stats["nll_sum"] += float(sample_nll_cpu.sum().item())
            for k in cfg.top_k:
                overall_stats[f"top{k}_correct"] += float(topk_hits[k].sum().item())

            for pid in per_player_stats:
                pid_mask = player_ids == pid
                pid_count = int(pid_mask.sum().item())
                if pid_count == 0:
                    continue
                bucket = per_player_stats[pid]
                bucket["count"] += pid_count
                bucket["nll_sum"] += float(sample_nll_cpu[pid_mask].sum().item())
                for k in cfg.top_k:
                    bucket[f"top{k}_correct"] += float(topk_hits[k][pid_mask].sum().item())

    per_player_report = {
        key: {
            "player_id": player.id,
            **_finalize_metrics(per_player_stats[player.id], cfg.top_k),
        }
        for key, player in data_cfg.players.items()
    }

    return {
        "config": {
            "model_type": cfg.model_type,
            "device": str(device),
            "elo_self": cfg.elo_self,
            "elo_oppo": cfg.elo_oppo,
            "elo_self_bucket": elo_self_bucket,
            "elo_oppo_bucket": elo_oppo_bucket,
            "elo_self_label": elo_labels[elo_self_bucket],
            "elo_oppo_label": elo_labels[elo_oppo_bucket],
            "batch_size": cfg.batch_size,
            "seed": cfg.seed,
            "test_parquet": str(cfg.test_parquet),
            "max_samples": max_samples,
            "total_test_rows": total_test_rows,
            "evaluated_positions": len(frame),
        },
        "overall": _finalize_metrics(overall_stats, cfg.top_k),
        "per_player": per_player_report,
    }


def run_baseline(cfg: BaselineConfig, *, max_samples: int | None = None) -> dict[str, Any]:
    """Load dataset + pretrained Maia-2 model, evaluate, and persist JSON report."""
    if not cfg.test_parquet.is_file():
        raise FileNotFoundError(f"Test parquet file not found: {cfg.test_parquet}")

    data_cfg = load_data_config(cfg.data_config)
    test_df = pd.read_parquet(cfg.test_parquet)
    model = load_pretrained_maia2(cfg)

    report = evaluate_zero_shot(model, test_df, cfg, data_cfg, max_samples=max_samples)
    cfg.output_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: python -m caissa_revocati.evaluation.baseline --config ..."""
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained Maia-2 zero-shot baseline on test.parquet."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to baseline YAML configuration (e.g. configs/baseline.yaml).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on evaluated test positions (deterministic seed sample).",
    )
    args = parser.parse_args(argv)

    cfg = load_baseline_config(args.config)
    report = run_baseline(cfg, max_samples=args.max_samples)
    overall = report["overall"]
    print(
        f"Zero-shot Maia-2 ({cfg.model_type}, n={overall['num_positions']}): "
        f"Top-1={overall.get('top1_accuracy')}, "
        f"Top-3={overall.get('top3_accuracy')}, "
        f"NLL={overall.get('nll')} -> {cfg.output_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
