"""Model retirement checks using only synthetic files and no network access."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from mdramp import download_assets, release_assets


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(release_assets, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(download_assets, "fetch", Mock(side_effect=AssertionError("download")))


def test_only_shared_dependencies_are_pinned():
    manifest = json.loads(download_assets.MANIFEST.read_text())
    assert set(manifest) == {"shared", "esm3"}
    assert all(name.startswith("shared/") for name in manifest["shared"]["files"])
    assert manifest["shared"]["files"] and manifest["esm3"]["files"]


def test_download_rejects_non_shared_destinations(tmp_path, monkeypatch):
    spec = tmp_path / "manifest.json"
    spec.write_text(json.dumps({"shared": {"files": {"retired/model.pt": {}}}}))
    monkeypatch.setattr(download_assets, "MANIFEST", spec)
    with pytest.raises(ValueError, match="outside shared"):
        download_assets.ensure_assets(tmp_path / "assets")
    download_assets.fetch.assert_not_called()


def test_alias_never_falls_back_to_a_nearby_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scorer.json").write_text("{}")
    for alias in ("legacy", "other", "unknown.txt", ""):
        with pytest.raises(ValueError, match="local"):
            release_assets.resolve_model(alias)
    assert not release_assets.ASSETS.exists()


def test_explicit_paths_are_local_and_do_not_create_a_registry(tmp_path):
    config = tmp_path / "scorer.json"
    checkpoint = tmp_path / "custom.pt"
    checkpoint.touch()
    config.write_text(json.dumps({"mic_checkpoint": checkpoint.name}))
    by_config = release_assets.resolve_model(config)
    by_checkpoint = release_assets.resolve_model(str(checkpoint))
    assert by_config == by_checkpoint
    assert by_config["kind"] == "Custom"
    assert Path(by_config["checkpoint"]) == checkpoint.resolve()
    assert not release_assets.ASSETS.exists()
    download_assets.fetch.assert_not_called()


def test_mismatched_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "other.pt"
    checkpoint.touch()
    (tmp_path / "scorer.json").write_text('{"mic_checkpoint": "custom.pt"}')
    with pytest.raises(ValueError, match="does not match"):
        release_assets.resolve_model(checkpoint)


@pytest.mark.parametrize("file", ["missing.json", "missing.pt"])
def test_missing_file_does_not_trigger_a_download(tmp_path, file):
    with pytest.raises(ValueError, match="not found"):
        release_assets.resolve_model(tmp_path / file)
    download_assets.fetch.assert_not_called()
    assert not release_assets.ASSETS.exists()
