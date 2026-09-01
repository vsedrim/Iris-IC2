from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from iris_ic2.data import (
    DatasetValidationError,
    IrisDataset,
    require_evaluation_basis,
)


def make_dataset() -> IrisDataset:
    images = np.zeros((4, 8, 12, 3), dtype=np.uint8)
    for index in range(len(images)):
        images[index] = index * 40
    return IrisDataset(
        images=images,
        labels=np.asarray([0, 0, 1, 1], dtype=np.uint8),
        dataset_names=np.full(4, "external-cohort"),
        sample_ids=np.asarray(["c-0", "c-1", "d-0", "d-1"]),
        person_ids=np.asarray(["pc-0", "pc-1", "pd-0", "pd-1"]),
        eyes=np.asarray(["L", "R", "L", "R"]),
        diagnosis_sources=np.full(4, "clinical_record"),
        diagnosis_verified=np.ones(4, dtype=np.bool_),
        source_image_paths=np.asarray([f"image-{index}.png" for index in range(4)]),
        source_image_hashes=np.asarray([f"{index:064x}" for index in range(4)]),
        metadata={
            "dataset_name": "external-cohort",
            "dataset_sha256": "a" * 64,
            "dataset_source": "doi:example/external-cohort",
            "person_identity_status": "provided_in_manifest",
            "clinical_label_status": "verified_dm2_control",
        },
    )


def test_safe_npz_round_trip_preserves_external_dataset_contract(tmp_path: Path) -> None:
    expected = make_dataset()

    expected.save(tmp_path)
    actual = IrisDataset.load(tmp_path / "dataset.npz")

    np.testing.assert_array_equal(actual.images, expected.images)
    np.testing.assert_array_equal(actual.dataset_names, expected.dataset_names)
    np.testing.assert_array_equal(actual.person_ids, expected.person_ids)
    np.testing.assert_array_equal(actual.diagnosis_verified, expected.diagnosis_verified)
    assert actual.metadata == expected.metadata
    with np.load(tmp_path / "dataset.npz", allow_pickle=False) as archive:
        assert set(archive.files) == {
            "images",
            "labels",
            "dataset_names",
            "sample_ids",
            "person_ids",
            "eyes",
            "diagnosis_sources",
            "diagnosis_verified",
            "source_image_paths",
            "source_image_hashes",
            "metadata_json",
        }


def test_saved_manifest_uses_required_external_columns(tmp_path: Path) -> None:
    dataset = make_dataset()

    dataset.save(tmp_path)

    header = (tmp_path / "manifest.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",")[:8] == [
        "dataset_name",
        "sample_id",
        "image_path",
        "person_id",
        "label",
        "eye",
        "diagnosis_source",
        "diagnosis_verified",
    ]


def test_sidecar_metadata_cannot_override_embedded_metadata(tmp_path: Path) -> None:
    dataset = make_dataset()
    dataset.save(tmp_path)
    dataset_hash_before = hashlib.sha256((tmp_path / "dataset.npz").read_bytes()).hexdigest()
    (tmp_path / "metadata.json").write_text(
        '{"person_identity_status":"provided_in_manifest"}', encoding="utf-8"
    )

    with pytest.raises(DatasetValidationError, match="does not match"):
        IrisDataset.load(tmp_path / "dataset.npz")

    dataset_hash_after = hashlib.sha256((tmp_path / "dataset.npz").read_bytes()).hexdigest()
    assert dataset_hash_after == dataset_hash_before


@pytest.mark.parametrize("missing_id", ["", "nan", "None", "null"])
def test_dataset_rejects_missing_person_identifiers(missing_id: str) -> None:
    dataset = make_dataset()
    dataset.person_ids[0] = missing_id

    with pytest.raises(DatasetValidationError, match="missing values"):
        dataset.validate()


def test_dataset_rejects_conflicting_labels_for_one_person() -> None:
    dataset = make_dataset()
    dataset.person_ids[2] = dataset.person_ids[0]

    with pytest.raises(DatasetValidationError, match="conflicting labels"):
        dataset.validate()


def test_evaluation_rejects_synthetic_identity_without_bypass() -> None:
    dataset = make_dataset()
    dataset.metadata["person_identity_status"] = "unverified_source_row_proxy"

    with pytest.raises(DatasetValidationError, match="real person identity"):
        require_evaluation_basis(dataset)


def test_evaluation_rejects_unverified_clinical_labels() -> None:
    dataset = make_dataset()
    dataset.diagnosis_verified[0] = False
    dataset.metadata["clinical_label_status"] = "unverified_diabetic_vs_control"

    with pytest.raises(DatasetValidationError, match="clinically sourced"):
        require_evaluation_basis(dataset)


def test_dataset_rejects_inconsistent_dataset_names() -> None:
    dataset = make_dataset()
    dataset.dataset_names[0] = "other-cohort"

    with pytest.raises(DatasetValidationError, match="exactly one dataset_name"):
        dataset.validate()
