# Project Rules

## Goal
Build a reproducible multi-style chess behavioral cloning system comparing 5 Grandmasters:
`tal`, `kasparov`, `fischer`, `karpov`, `petrosian`.
Core architecture: pretrained Maia-2 backbone (frozen) + learnable Player Embeddings + FiLM conditioning + legal action masking.

## Architecture & Code Organization
- All reusable logic MUST live inside the Python package under `src/caissa_revocati/`. Never put parsing, training, or evaluation logic inside Jupyter notebooks.
- Notebooks in `notebooks/` are thin execution wrappers only (for Google Colab).
- All hyperparameters, paths, ply ranges, seeds, and Stockfish limits MUST live in `configs/*.yaml`. No hardcoded magic numbers in `src/`.

## Strict Scientific & ML Guardrails
1. **No silent fallbacks or mocked weights:** If pretrained weights (Maia-2) or external binaries (Stockfish) fail to load, raise an explicit error immediately. NEVER substitute a randomly initialized model or dummy data to make scripts or tests pass.
2. **Zero data leakage:**
   - Deduplicate games across ALL 5 player PGN files BEFORE splitting using canonical UCI move sequences (if a game is a prefix of another, keep the longest).
   - Split train/val/test strictly by `game_id` (`GroupShuffleSplit` or deterministic group split), NEVER by individual board position.
   - Ignore unreliable historical Elo tags in PGN headers.
3. **Legal action masking:** Illegal moves MUST receive `-inf` (or `-1e9` in fp16/bf16-safe masking) before softmax in both training and inference. Verify illegal move probability == 0.0.
4. **FiLM identity initialization:** FiLM layers MUST be initialized so that at step 0 `gamma = 1`, `beta = 0` (exact identity pass-through of pretrained features).

## GitHub & Engineering Workflow
- Work on ONE GitHub Issue at a time. Inspect it first via `gh issue view <N>`.
- Always create a branch `feat/issue-<N>-<short-name>` from `main`.
- Every new module requires unit tests under `tests/`.
- Before stopping, run `ruff check .` and `pytest`.
- NEVER merge to `main` or close an issue autonomously; stop and report results for human review.
