"""Feature-cache key (no model or data needed)."""

from pathlib import Path

from lq.probs.features import feature_cache_path

BASE = "artifacts/features/resnet50_cifar10_train.npy"


def test_cache_path_is_stable_and_stays_in_its_folder():
    path = feature_cache_path(BASE, 224)
    assert path == feature_cache_path(BASE, 224)
    assert path.parent == Path(BASE).parent
    assert path.suffix == ".npy"


def test_cache_path_changes_with_every_setting():
    paths = {
        feature_cache_path(BASE, 224, "resnet50", "IMAGENET1K_V2"),
        feature_cache_path(BASE, 128, "resnet50", "IMAGENET1K_V2"),
        feature_cache_path(BASE, 224, "resnet18", "IMAGENET1K_V2"),
        feature_cache_path(BASE, 224, "resnet50", "IMAGENET1K_V1"),
    }
    assert len(paths) == 4
