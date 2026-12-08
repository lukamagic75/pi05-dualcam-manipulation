"""Dual RGB preprocessing for the official π0.5 policy."""
from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path

from track3_data import HEIGHT, WIDTH, Window
import numpy as np
import torch
from plan_b_adapter import ACTION_PAD, Batch, PlanBAdapter, make_config as reference_config
from plan_b_data import ACTION_DIM, HORIZON, STATE_DIM
from strict_adapter import OBS_STATE, OTHER_CAMERAS, WRIST, batch_to_device
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import resize_with_pad_torch

BASE, RIGHT = OTHER_CAMERAS
CAMERAS = (BASE, WRIST, RIGHT)


def make_config(checkpoint: Path | None = None, *, device: str = "cpu", dtype: str = "float32",
                gradient_checkpointing: bool = False) -> PI05Config:
    """Preserve checkpoint settings and set the official image order to base, left, right."""
    cfg = reference_config(checkpoint, device=device, dtype=dtype,
                           gradient_checkpointing=gradient_checkpointing)
    cfg.input_features = {key: cfg.input_features[key] for key in (*CAMERAS, OBS_STATE)}
    return cfg


class Track3Adapter(PlanBAdapter):
    """Reuse official language processing, quantiles and physical action decoding."""

    def prepare_batch(self, wrist_rgb: np.ndarray, state: np.ndarray, tasks: Sequence[str], *,
                      base_rgb: np.ndarray, action: np.ndarray | None = None,
                      action_mask: np.ndarray | None = None, device: str | torch.device = "cpu") -> Batch:
        """Prepare both physical cameras and optional supervision for PI05.

        Args:
            wrist_rgb: Batched 144 × 192 wrist RGB in uint8.
            state: Physical or augmented B × 20 state.
            tasks: One instruction per row.
            base_rgb: Matching batched panorama.
            action: Optional B × 50 × 10 encoded action.
            action_mask: True at supervised target slots.
            device: Destination for processed tensors.

        Returns:
            Model batch. PI05 supplies its masked black right camera when the key is absent.
        """
        count = len(tasks)
        if not count or state.shape != (count, STATE_DIM) or not np.isfinite(state).all():
            raise ValueError("Invalid state or empty batch")
        raw: Batch = {OBS_STATE: torch.tensor(state, dtype=torch.float32), "task": list(tasks)}
        for key, images in ((BASE, base_rgb), (WRIST, wrist_rgb)):
            if images.shape != (count, HEIGHT, WIDTH, 3) or images.dtype != np.uint8:
                raise ValueError(f"Invalid {key} dimensions or dtype")
            image = torch.tensor(images).permute(0, 3, 1, 2).contiguous().float().div_(255)
            raw[key] = resize_with_pad_torch(image, *self.processors.image_resolution).clamp_(0, 1)
        if (action is None) != (action_mask is None):
            raise ValueError("Action and mask must be supplied together")
        if action is not None and action_mask is not None:
            if (action.shape != (count, HORIZON, ACTION_DIM) or action_mask.shape != (count, HORIZON)
                    or action_mask.dtype != np.bool_ or not action_mask[:, 0].all()):
                raise ValueError("Invalid supervised action window")
            raw["action"] = torch.tensor(action, dtype=torch.float32)
            raw[ACTION_PAD] = torch.from_numpy(~action_mask)
        batch, _, _ = self.processors.prepare(raw)
        return batch_to_device(batch, device)

    def prepare_window(self, window: Window, device: str | torch.device = "cpu") -> Batch:
        """Prepare the observation through the same pathway used by the SSH actor."""
        return self.prepare_batch(window.wrist_rgb[None], window.state[None], [window.task],
                                  base_rgb=window.base_rgb[None], action=window.action[None],
                                  action_mask=window.action_mask[None], device=device)
