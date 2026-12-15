"""Download the pretrained backbones the application trains with, so training also works offline.

Anomalib builds its models on pretrained ``timm`` backbones, which are fetched from the Hugging
Face hub the first time a model is trained and then kept in the user's cache folder.  Running this
script during installation moves that download to a moment when the PC is known to be online.

    python scripts/download_weights.py          # the Standard and Quick check models
    python scripts/download_weights.py --all    # every Quick Train and comparison model
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

# Run from the repository root (python scripts/download_weights.py) or as a module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Importing the application package first loads a current Visual C++ runtime before PyTorch.
from app.core.training_presets import PRESETS  # noqa: E402

# timm names of the backbones used by models that are not SuperADD.
PADIM_BACKBONE = "resnet18"
PATCHCORE_BACKBONE = "wide_resnet50_2"


def backbones(include_all: bool) -> list[tuple[str, str]]:
    """Return ``(description, timm identifier)`` for every backbone to download."""
    selected: list[tuple[str, str]] = []
    for preset in PRESETS:
        if preset.superadd_backbone_id and (include_all or preset.key == "standard"):
            selected.append((f"{preset.title} (SuperADD)", preset.superadd_backbone_id))
    selected.append(("Quick check (PaDiM)", PADIM_BACKBONE))
    if include_all:
        selected.append(("PatchCore", PATCHCORE_BACKBONE))
    return selected


def main(include_all: bool = False) -> int:
    try:
        import timm
    except Exception as exc:  # noqa: BLE001 - any import failure means the environment is incomplete
        raise SystemExit(f"timm is required to download weights: {exc}") from exc

    failures = 0
    for description, identifier in backbones(include_all):
        print(f"{description}: {identifier} ...", flush=True)
        try:
            timm.create_model(identifier, pretrained=True)
        except Exception as exc:  # noqa: BLE001 - network, disk and hub errors are all reported the same way
            failures += 1
            print(f"  NOT downloaded: {exc}", flush=True)
        else:
            print("  ready", flush=True)
    if failures:
        print(f"{failures} backbone(s) could not be downloaded; they are fetched at the first training instead.")
        return 1
    print("Pretrained weights are ready.")
    return 0


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--all", action="store_true", help="also download the High accuracy and PatchCore backbones")
    raise SystemExit(main(include_all=parser.parse_args().all))
