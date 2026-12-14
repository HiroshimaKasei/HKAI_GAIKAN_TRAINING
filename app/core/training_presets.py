"""Ready-made model choices for the Quick Train workflow.

A preset only selects the model and its backbone.  Device, seeds, threshold
calibration and acceptance limits keep whatever the project already holds, so
applying a preset never discards a deliberate advanced setting.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from app.models.training_config import TrainingConfig

MINIMUM_GOOD_IMAGES = 4
RECOMMENDED_GOOD_IMAGES = 50


@dataclass(frozen=True, slots=True)
class TrainingPreset:
    """One operator-facing model choice."""

    key: str
    title: str
    description: str
    model_name: str
    superadd_backbone_id: str = ""
    exportable: bool = False


PRESETS: tuple[TrainingPreset, ...] = (
    TrainingPreset(
        key="standard",
        title="Standard (recommended)",
        description=(
            "SuperADD with the DINOv3 Small+ backbone. Balanced speed and accuracy. "
            "The trained model can be exported as a Torch package."
        ),
        model_name="super_add",
        superadd_backbone_id="vit_small_plus_patch16_dinov3.lvd1689m",
        exportable=True,
    ),
    TrainingPreset(
        key="accurate",
        title="High accuracy",
        description=(
            "SuperADD with the DINOv3 Base backbone. Slower to train and to inspect. "
            "The trained model can be exported as a Torch package."
        ),
        model_name="super_add",
        superadd_backbone_id="vit_base_patch16_dinov3.lvd1689m",
        exportable=True,
    ),
    TrainingPreset(
        key="quick",
        title="Quick check",
        description=(
            "PaDiM. Trains in seconds and also runs on CPU. Use it for a first look; "
            "this model cannot be exported."
        ),
        model_name="padim",
    ),
)

DEFAULT_PRESET_KEY = "standard"


def get_preset(key: str) -> TrainingPreset:
    """Return the preset with ``key``."""
    for preset in PRESETS:
        if preset.key == key:
            return preset
    raise ValueError(f"Unknown training preset: {key}")


def apply_preset(config: TrainingConfig, preset: TrainingPreset) -> TrainingConfig:
    """Return a copy of ``config`` that trains the preset's model."""
    updated = replace(
        config,
        model_name=preset.model_name,
        max_epochs=1,
        target_training_steps=None,
        dinomaly_encoder_id="",
    )
    if preset.superadd_backbone_id:
        updated = replace(
            updated,
            superadd_backbone_id=preset.superadd_backbone_id,
            superadd_precision="float32",
        )
    return updated


def matching_preset(config: TrainingConfig) -> TrainingPreset | None:
    """Return the preset that ``config`` already represents, or ``None`` for custom settings."""
    for preset in PRESETS:
        if _normalized(config.model_name) != _normalized(preset.model_name):
            continue
        if preset.superadd_backbone_id and (
            config.superadd_backbone_id != preset.superadd_backbone_id or config.superadd_precision != "float32"
        ):
            continue
        return preset
    return None


def _normalized(model_name: str) -> str:
    return "".join(character for character in model_name.casefold() if character.isalnum())
