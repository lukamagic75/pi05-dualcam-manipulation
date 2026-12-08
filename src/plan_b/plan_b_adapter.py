"""Shared official π0.5 processing and Plan B physical action decoding."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import sys

import numpy as np
import torch
from numpy.typing import NDArray

from plan_b_data import (
    ACTION_DIM, ARM_DIM, EXECUTION_STEPS, HORIZON, SPREAD, STATE_DIM, Stats, Window,
)

# Avoid writing bytecode in the read-only reference checkout.
sys.dont_write_bytecode = True
REFERENCE = Path(os.environ.get("PI05_FSDP_REFERENCE", str(Path(__file__).resolve().parents[2] / "third_party/fsdp2_reference")))
REFERENCE_CODE = REFERENCE / "orbit-C" / "code"
REFERENCE_ENTRY = REFERENCE / "orbit-C" / "runs" / "coverage-unweighted-1500-to10000-v1" / "entry"
OFFICIAL_SUPPORT = Path(os.environ.get("PI05_OFFICIAL_SUPPORT", str(Path(__file__).resolve().parents[2] / "third_party/pi05_official_code")))
sys.path.extend(map(str, (REFERENCE, REFERENCE_CODE, REFERENCE_ENTRY, OFFICIAL_SUPPORT)))

from strict_adapter import (  # noqa: E402
    ACTION_PAD, BASE_SHA256, OBS_STATE, WRIST, Processors, batch_to_device, make_config,
)
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402

Batch = dict[str, torch.Tensor | list[str]]


class PlanBAdapter:
    """Apply the same official image, quantile and language processors on both entry points."""

    def __init__(self, config: PI05Config, stats: Stats, tokenizer_model: Path) -> None:
        self.processors = Processors(config, stats, openpi_tokenizer_model=tokenizer_model)

    def prepare_batch(
        self, rgb: NDArray[np.uint8], state: NDArray[np.float32], tasks: Sequence[str],
        *, action: NDArray[np.float32] | None = None,
        action_mask: NDArray[np.bool_] | None = None,
        device: str | torch.device = "cpu",
    ) -> Batch:
        """Prepare batched wrist RGB, state tokens and optionally masked action targets.

        Args:
            rgb: RGB with shape [B,H,W,3] and dtype uint8.
            state: Raw or augmented observations with shape [B,20].
            tasks: One English instruction per observation.
            action: Optional encoded targets with shape [B,50,10].
            action_mask: Boolean supervision mask with shape [B,50].
            device: Destination of the processed tensors.

        Returns:
            Official model inputs with normalized state and optional targets.
        """
        count = len(tasks)
        if (not count or rgb.ndim != 4 or rgb.shape[0] != count or rgb.shape[-1] != 3
                or rgb.dtype != np.uint8 or state.shape != (count, STATE_DIM)):
            raise ValueError("expected B×H×W×3 uint8 RGB, B×20 state and B tasks")
        if (action is None) != (action_mask is None):
            raise ValueError("action and action_mask must be provided together")
        raw: Batch = {
            WRIST: torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float().div_(255),
            OBS_STATE: torch.from_numpy(np.array(state, dtype=np.float32, copy=True)),
            "task": list(tasks),
        }
        if action is not None and action_mask is not None:
            if (action.shape != (count, HORIZON, ACTION_DIM)
                    or action_mask.dtype != np.bool_ or action_mask.shape != (count, HORIZON)
                    or not action_mask[:, 0].all()):
                raise ValueError("invalid action/mask shape or invalid first slot")
            raw["action"] = torch.from_numpy(np.array(action, dtype=np.float32, copy=True))
            raw[ACTION_PAD] = torch.from_numpy(~action_mask)
        batch, _, _ = self.processors.prepare(raw)
        return batch_to_device(batch, device)

    def prepare_window(self, window: Window, device: str | torch.device = "cpu") -> Batch:
        """Prepare a training or open-loop window through the shared processor."""
        return self.prepare_batch(
            window.rgb[None], window.state[None], [window.task],
            action=window.action[None], action_mask=window.action_mask[None], device=device,
        )

    def decode_execution(
        self, pred_50x10: torch.Tensor, raw_state_20d: NDArray[np.float32] | torch.Tensor,
    ) -> torch.Tensor:
        """Denormalize the first eight slots and reconstruct absolute physical targets.

        Args:
            pred_50x10: Normalized predictions with optional batch dimension.
            raw_state_20d: Matching query-time state, in physical units.

        Returns:
            CPU float32 actions with shape [8,10] or [B,8,10].
        """
        squeeze = pred_50x10.ndim == 2
        predictions = pred_50x10.unsqueeze(0) if squeeze else pred_50x10
        state = torch.as_tensor(raw_state_20d, dtype=torch.float32, device="cpu")
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if (predictions.ndim != 3 or predictions.shape[1:] != (HORIZON, ACTION_DIM)
                or state.shape != (len(predictions), STATE_DIM)):
            raise ValueError("complete 50×10 predictions and matching 20D states are required")
        if not bool(torch.isfinite(predictions).all()) or not bool(torch.isfinite(state).all()):
            raise ValueError("nonfinite prediction or observation")
        out = self.processors.restore_actions(predictions[:, :EXECUTION_STEPS].float())
        out[..., :ARM_DIM] += state[:, None, :ARM_DIM]
        out[..., SPREAD] = 0
        return out[0] if squeeze else out
