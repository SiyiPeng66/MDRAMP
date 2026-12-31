"""Local model bundles selected by an explicit file path."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("MDRAMP_ASSETS", ROOT / "assets")).resolve()
KEYS = (
    "esm_checkpoint", "scaler", "amp_prior", "membrane", "target_affinity",
    "target_embeddings", "target_embedding_metadata", "panel_manifest", "mic_checkpoint",
)


def model_path(name: str | Path) -> Path:
    """Require an explicit file instead of inferring a bundle from its directory."""
    path = Path(name).expanduser()
    if path.suffix not in {".json", ".pt"}:
        raise ValueError("Expected a local .json or .pt model path")
    return path


def resolve_model(name: str | Path) -> dict:
    requested = model_path(name)
    if not requested.is_file():
        raise ValueError(f"Model file not found: {requested}")
    is_checkpoint = requested.suffix == ".pt"
    requested = requested.resolve()
    path = requested.with_name("scorer.json") if is_checkpoint else requested
    if not path.is_file():
        raise ValueError(f"Model configuration not found: {path}")

    config = json.loads(path.read_text(encoding="utf-8"))
    if is_checkpoint and (path.parent / config.get("mic_checkpoint", "")).resolve() != requested:
        raise ValueError("Custom checkpoint does not match companion scorer.json")
    resolved = {key: str((path.parent / config[key]).absolute()) for key in KEYS if key in config}
    generator = (path.parent / config.get("generator", "generator.pt")).absolute()

    # Only shared dependencies are managed. Local bundles have no registry.
    shared = (ASSETS / "shared").resolve()
    dependencies = [file for file in (*resolved.values(), generator)
                    if Path(file).resolve().is_relative_to(shared)]
    if dependencies:
        from mdramp.download_assets import ensure_assets
        ensure_assets(ASSETS, dependencies)
    for key, file in resolved.items():
        if not Path(file).is_file():
            raise ValueError(f"Missing model asset {key}: {file}")
    return {
        "scorer_config": str(path),
        "checkpoint": resolved.get("mic_checkpoint"),
        "kind": "Custom",
        "generator": str(generator),
        "config": {**config, **resolved},
    }
