"""Installed Anomalib model catalog coverage tests."""

import pytest

from app.core.model_registry import ModelRegistry, ModelSupportLevel


def test_registry_uses_evidence_based_model_lifecycle_levels() -> None:
    registry = ModelRegistry()

    assert [definition.key for definition in registry.all()] == [
        "patchcore",
        "padim",
        "dinomaly_dinov2",
        "dinomaly_dinov3",
        "anomaly_dino",
        "super_add",
        "efficient_ad",
        "supersimplenet",
    ]
    assert {definition.anomalib_class_name for definition in registry.official_anomalib_models()} == {
        "Patchcore",
        "Padim",
        "Dinomaly",
        "AnomalyDINO",
        "SuperADD",
        "EfficientAd",
        "Supersimplenet",
    }
    assert [definition.key for definition in registry.production_models()] == ["super_add", "efficient_ad"]
    assert registry.get("super_add").supports_export
    assert registry.get("super_add").support_level is ModelSupportLevel.TORCH_EXPORT_VALIDATED
    assert registry.get("efficient_ad").supports_export
    assert registry.get("efficient_ad").support_level is ModelSupportLevel.TORCH_EXPORT_VALIDATED
    assert all(
        not definition.supports_export
        for definition in registry.all()
        if definition.key not in {"super_add", "efficient_ad"}
    )
    assert all(
        registry.get(key).support_level is ModelSupportLevel.TRAINING_VALIDATED
        for key in ("patchcore", "padim", "dinomaly_dinov2", "dinomaly_dinov3")
    )


def test_dinomaly_variants_have_distinct_encoder_identities_and_share_stock_implementation() -> None:
    registry = ModelRegistry()
    dinov2 = registry.get("dinomaly_dinov2")
    dinov3 = registry.get("dinomaly_dinov3")

    assert dinov2.model_variant == "dinomaly_dinov2"
    assert dinov3.model_variant == "dinomaly_dinov3"
    assert dinov2.anomalib_class_name == "Dinomaly"
    assert dinov3.anomalib_class_name == "Dinomaly"
    assert dinov2.official_anomalib_implementation
    assert dinov3.official_anomalib_implementation
    assert dinov3.support_level is ModelSupportLevel.TRAINING_VALIDATED
    assert dinov2.encoder_family == "DINOv2"
    assert dinov3.encoder_family == "DINOv3"
    with pytest.raises(ValueError, match="Unsupported Anomalib model"):
        registry.get("Dinomaly")
