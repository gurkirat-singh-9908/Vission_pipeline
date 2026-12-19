"""Synthetic unit tests for TargetModel appearance scoring and view bank."""

from __future__ import annotations

import numpy as np

from src.config import TargetModelConfig
from src.target_model import TargetModel


def _solid_frame(bgr: tuple[int, int, int], size: tuple[int, int] = (120, 120)) -> np.ndarray:
    frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    frame[:, :] = bgr
    return frame


def test_appearance_score_distinguishes_colors() -> None:
    cfg = TargetModelConfig(max_views=8, view_diff_threshold=0.15)
    model = TargetModel(cfg)

    red_frame = _solid_frame((0, 0, 220))
    blue_frame = _solid_frame((220, 0, 0))
    mask = np.full((120, 120), 255, dtype=np.uint8)
    bbox = (20, 20, 60, 60)

    model.initialize(red_frame, mask, bbox)
    same_score = model.appearance_score(red_frame[20:80, 20:80])
    diff_score = model.appearance_score(blue_frame[20:80, 20:80])

    assert 0.85 <= same_score <= 1.0
    assert 0.0 <= diff_score < 0.45
    assert same_score > diff_score + 0.4


def test_appearance_score_robust_to_value_shift() -> None:
    cfg = TargetModelConfig(hue_weight=0.5, sat_weight=0.4, val_weight=0.1)
    model = TargetModel(cfg)

    bright_green = _solid_frame((30, 220, 30))
    dim_green = _solid_frame((15, 130, 15))
    mask = np.full((120, 120), 255, dtype=np.uint8)
    model.initialize(bright_green, mask, (10, 10, 50, 50))

    score_dim = model.appearance_score(dim_green[10:60, 10:60])
    assert score_dim >= 0.70


def test_view_templates_capped_at_max_views() -> None:
    cfg = TargetModelConfig(max_views=8, view_diff_threshold=0.05, template_size=16)
    model = TargetModel(cfg)
    rng = np.random.default_rng(7)

    base = _solid_frame((20, 180, 220), (64, 64))
    mask = np.full((64, 64), 255, dtype=np.uint8)
    model.initialize(base, mask, (8, 8, 40, 40))
    assert model.num_views == 1

    # Add 15 distinct crops with forced update to verify hard cap and anchor retention.
    anchor = model.views[0].copy()
    for i in range(15):
        crop = rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)
        crop[:20, :20] = (i * 15 % 255, (255 - i * 12) % 255, (i * 30) % 255)
        model.update(crop, force=True)

    assert model.num_views == 8
    assert np.allclose(model.views[0], anchor)


def test_update_ignores_identical_view() -> None:
    cfg = TargetModelConfig(max_views=8, view_diff_threshold=0.18)
    model = TargetModel(cfg)

    frame = _solid_frame((20, 200, 40), (80, 80))
    mask = np.full((80, 80), 255, dtype=np.uint8)
    model.initialize(frame, mask, (10, 10, 40, 40))

    added = model.update(frame[10:50, 10:50])
    assert added is False
    assert model.num_views == 1
