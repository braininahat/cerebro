"""NPFConfig — all searchable axes for NPF experiments.

Single dataclass with defaults. YAML files override defaults via load_config().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class NPFConfig:
    """All searchable axes for the NPF grid."""

    # === Representation source ===
    repr_source: str = "tribe_frozen"  # "tribe_frozen" | "lejepa_eeg" | "hybrid"

    # === Probe architecture ===
    probe_type: str = "kan"  # "linear" | "mlp" | "kan" | "kan_fno" | "kan_gno"
    probe_hidden_dim: int = 32
    probe_layers: int = 2
    kan_variant: str = "fast_kan"  # forge create_head() key
    kan_grid_size: int = 8

    # === Input representation ===
    input_repr: str = "tribe_roi"  # "tribe_deep" | "tribe_final" | "tribe_roi" | "eeg_only"
    use_leadfield_projection: bool = True

    # === Spatial treatment ===
    spatial: str = "pointwise"  # "pointwise" | "field_fno" | "graph" | "pooled"

    # === Target ===
    target: str = "exponent"  # "exponent" | "exponent_offset" | "delta_exponent"

    # === specparam ===
    specparam_freq_range: tuple[float, float] = (1.0, 40.0)
    specparam_window_sec: float = 2.0
    specparam_step_sec: float = 0.5

    # === LeJEPA-EEG (Paper B) ===
    n_channels: int = 129
    patch_time: int = 32
    embed_dim: int = 256
    encoder_layers: int = 6
    predictor_layers: int = 4
    n_heads: int = 8
    lambda_sigreg: float = 1.0
    sigreg_knots: int = 17
    sigreg_num_slices: int = 256

    # === Distillation ===
    distill_temperature: float = 0.07
    distill_tribe_dim: int = 1024

    # === Forward model ===
    montage: str = "GSN-HydroCel-129"
    source_spacing: str = "ico4"
    conductivity: tuple[float, float, float] = (0.3, 0.006, 0.3)

    # === Training ===
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 32
    max_epochs: int = 200
    early_stopping_patience: int = 15
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    seed: int = 42

    # === Data ===
    hbn_root: str = ""
    cache_dir: str = "./cache/npf"
    train_releases: list[str] = field(default_factory=lambda: [
        "R2", "R3", "R4", "R7", "R8", "R9", "R10", "R11"
    ])
    val_releases: list[str] = field(default_factory=lambda: ["R1", "R6"])
    movies: list[str] = field(default_factory=lambda: [
        "DespicableMe", "ThePresent", "DiaryOfAWimpyKid", "FunwithFractals"
    ])
    max_subjects: int = 0

    # === wandb ===
    wandb_project: str = "npf"
    wandb_tags: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.repr_source}-{self.probe_type}-{self.spatial}-{self.target}"


def load_config(config_path: str | Path) -> NPFConfig:
    """Load NPFConfig from a YAML file, merging over defaults.

    YAML keys that aren't valid config fields are ignored with a warning.
    """
    with open(config_path) as f:
        overrides = yaml.safe_load(f) or {}

    config = NPFConfig()
    for key, value in overrides.items():
        if hasattr(config, key):
            expected = type(getattr(config, key))
            if expected in (float, int, bool, str) and not isinstance(value, expected):
                value = expected(value)
            setattr(config, key, value)
        else:
            print(f"Warning: unknown config key '{key}', ignoring")

    return config
