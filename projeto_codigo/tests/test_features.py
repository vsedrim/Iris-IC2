from __future__ import annotations

import numpy as np
import pytest

from iris_ic2.data import IrisDataset
from iris_ic2.features import FEATURE_GROUPS, extract_feature_table


def textured_dataset() -> IrisDataset:
    random = np.random.default_rng(42)
    images = random.integers(0, 256, size=(4, 64, 128, 3), dtype=np.uint8)
    return IrisDataset(
        images=images,
        labels=np.asarray([0, 0, 1, 1], dtype=np.uint8),
        dataset_names=np.full(4, "synthetic-external"),
        sample_ids=np.asarray(["c0", "c1", "d0", "d1"]),
        person_ids=np.asarray(["pc0", "pc1", "pd0", "pd1"]),
        eyes=np.asarray(["L", "R", "L", "R"]),
        diagnosis_sources=np.full(4, "clinical_record"),
        diagnosis_verified=np.ones(4, dtype=np.bool_),
        source_image_paths=np.asarray([f"image-{index}.png" for index in range(4)]),
        source_image_hashes=np.asarray([f"{index:064x}" for index in range(4)]),
        metadata={
            "dataset_name": "synthetic-external",
            "dataset_sha256": "b" * 64,
            "dataset_source": "synthetic test fixture",
            "person_identity_status": "provided_in_manifest",
            "clinical_label_status": "verified_dm2_control",
        },
    )


def test_feature_groups_are_limited_to_classic_and_color() -> None:
    assert FEATURE_GROUPS == ("classic", "color")


def test_classic_and_color_features_are_finite_and_named() -> None:
    table = extract_feature_table(textured_dataset(), FEATURE_GROUPS)

    assert table.values.shape[0] == 4
    assert table.values.shape[1] == len(table.names)
    assert np.all(np.isfinite(table.values))
    assert set(table.groups) == {"classic", "color"}
    assert any("haralick" in name for name in table.names)
    assert any(name == "color_hsv_c0_mean" for name in table.names)
    assert any(name == "color_lab_c2_skew" for name in table.names)
    assert any("sector_3" in name and "hist" in name for name in table.names)


def test_photometric_variant_preserves_schema_and_changes_values() -> None:
    dataset = textured_dataset()
    original = extract_feature_table(dataset, ("color",), variant="original")
    darker = extract_feature_table(dataset, ("color",), variant="brightness_low")

    np.testing.assert_array_equal(original.names, darker.names)
    assert not np.allclose(original.values, darker.values)


def test_unknown_feature_group_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown feature groups"):
        extract_feature_table(textured_dataset(), ("unsupported",))
