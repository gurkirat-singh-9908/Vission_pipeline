"""Typed configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    """File and directory paths used by the pipeline."""

    video: str = "data.webm"
    output_dir: str = "output"
    annotated_video: str = "output/annotated.mp4"
    track_csv: str = "output/track.csv"
    auditor_results: str = "output/auditor.jsonl"
    cache_frames_dir: str = "cache/frames"
    sam2_checkpoint: str = "checkpoints/sam2.1_hiera_tiny.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"


@dataclass(frozen=True)
class TargetModelConfig:
    """HSV appearance model and view bank parameters."""

    hue_bins: int = 30
    sat_bins: int = 32
    val_bins: int = 16
    hue_weight: float = 0.50
    sat_weight: float = 0.40
    val_weight: float = 0.10
    min_sat: int = 30
    min_val: int = 25
    max_val: int = 245
    max_views: int = 8
    view_diff_threshold: float = 0.18
    template_size: int = 48
    hist_score_weight: float = 0.65
    template_score_weight: float = 0.35
    size_ema_alpha: float = 0.08
    update_min_score: float = 0.60


@dataclass(frozen=True)
class MeasurementConfig:
    """ROI extraction, back-projection, contour filtering, and gating."""

    roi_scale: float = 2.2
    roi_scale_coasting: float = 2.6
    min_roi_size: int = 64
    backproj_threshold: int = 25
    morph_kernel: int = 5
    min_area_ratio: float = 0.25
    max_area_ratio: float = 3.2
    min_aspect_ratio: float = 0.35
    max_aspect_ratio: float = 2.85
    use_camshift: bool = True
    max_mahalanobis_dist: float = 4.2
    max_pixel_dist_factor: float = 1.35
    min_pixel_dist: float = 40.0
    dist_penalty_weight: float = 0.08
    structure_score_weight: float = 0.25
    min_appearance_score: float = 0.35
    relock_min_appearance_score: float = 0.50
    lost_max_candidates: int = 8
    full_scene_min_interval: int = 25
    full_scene_max_interval: int = 60
    full_scene_min_score: float = 0.58
    full_scene_switch_margin: float = 0.12
    full_scene_confirm_hits: int = 2
    occlusion_score_drop_ratio: float = 0.65
    occlusion_min_area_ratio: float = 0.45
    occlusion_max_area_ratio: float = 1.90
    occlusion_min_structure: float = 0.35


@dataclass(frozen=True)
class KalmanConfig:
    """Constant-velocity Kalman filter and state machine parameters."""

    process_noise_pos: float = 1.0
    process_noise_size: float = 0.25
    process_noise_vel: float = 4.0
    measurement_noise_pos: float = 4.0
    measurement_noise_size: float = 9.0
    init_error_cov: float = 10.0
    max_coast_frames: int = 45
    relock_confirm_frames: int = 5
    velocity_damping: float = 0.90
    coasting_velocity_damping: float = 0.96
    occlusion_meas_noise_scale: float = 16.0
    low_conf_meas_noise_max: float = 25.0


@dataclass(frozen=True)
class AuditorConfig:
    """Scaled-down sparse background SAM 2 auditor and agreement parameters."""

    enabled: bool = True
    audit_every: int = 180
    frame_stride: int = 60
    sam_image_size: int = 512
    max_side: int = 512
    disagree_streak_limit: int = 2
    agree_iou_threshold: float = 0.35
    agree_center_dist_factor: float = 0.75
    agree_min_center_px: float = 35.0
    min_mask_score: float = 0.0
    min_mask_area_px: int = 16
    jpeg_quality: int = 75
    async_loading_frames: bool = True
    offload_video_to_cpu: bool = True
    offload_state_to_cpu: bool = True
    poll_timeout_s: float = 0.001


@dataclass(frozen=True)
class ACPConfig:
    """Async ACP web-search object identification settings (reuses master_acp.py)."""

    enabled: bool = True
    refresh_s: float = 12.0
    closeup_cooldown_s: float = 4.0
    closeup_area_ratio: float = 1.85
    model_id: str = "gemini-4-hydrogen-low"


@dataclass(frozen=True)
class VizConfig:
    """Visualization and video-writer settings."""

    show_hud: bool = True
    show_mask: bool = False
    show_roi: bool = False
    show_prediction: bool = False
    output_codec: str = "mp4v"
    window_name: str = "Phase1 Tracker"
    window_scale: float = 2.5
    target_height: int = 720


@dataclass(frozen=True)
class MetricsConfig:
    """Telemetry and logging settings."""

    fps_window: int = 60
    log_level: str = "INFO"


@dataclass(frozen=True)
class TrackerConfig:
    """Root configuration aggregating every module section."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    target_model: TargetModelConfig = field(default_factory=TargetModelConfig)
    measurement: MeasurementConfig = field(default_factory=MeasurementConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    auditor: AuditorConfig = field(default_factory=AuditorConfig)
    acp: ACPConfig = field(default_factory=ACPConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)


def _build_section(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    """Construct a frozen dataclass section from a dict, rejecting unknown keys."""
    if not raw:
        return cls()
    valid = {f.name for f in fields(cls)}
    unknown = sorted(set(raw.keys()) - valid)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {unknown}")
    return cls(**raw)


def load_config(path: str | Path = "config.yaml") -> TrackerConfig:
    """Load and validate pipeline configuration from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
    return TrackerConfig(
        paths=_build_section(PathsConfig, data.get("paths")),
        target_model=_build_section(TargetModelConfig, data.get("target_model")),
        measurement=_build_section(MeasurementConfig, data.get("measurement")),
        kalman=_build_section(KalmanConfig, data.get("kalman")),
        auditor=_build_section(AuditorConfig, data.get("auditor")),
        acp=_build_section(ACPConfig, data.get("acp")),
        viz=_build_section(VizConfig, data.get("viz")),
        metrics=_build_section(MetricsConfig, data.get("metrics")),
    )
