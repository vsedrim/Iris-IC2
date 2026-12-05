from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from iris_ic2.data import (
    PROVIDED_IDENTITY_STATUS,
    DatasetValidationError,
    IrisDataset,
    require_evaluation_basis,
    require_feasibility_basis,
)
from iris_ic2.preprocessing import prepare_external_manifest


def synthetic_eye(pupil_radius: int) -> np.ndarray:
    size = 256
    y, x = np.ogrid[:size, :size]
    distance = np.sqrt((x - 128) ** 2 + (y - 128) ** 2)
    image = np.full((size, size, 3), 235, dtype=np.uint8)
    image[distance <= 90] = [75, 125, 155]
    image[distance <= pupil_radius] = [8, 8, 8]
    return image


def base_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset_name": ["independent-clinical-cohort"] * 2,
            "sample_id": ["control-left", "dm2-left"],
            "image_path": ["control.png", "dm2.png"],
            "person_id": ["person-control", "person-dm2"],
            "label": [0, 1],
            "eye": ["L", "L"],
            "diagnosis_source": ["clinical_record", "clinical_record"],
            "diagnosis_verified": [True, True],
        }
    )


def test_external_manifest_requires_every_contract_column(tmp_path: Path) -> None:
    manifest = base_manifest().drop(columns="dataset_name")
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    with pytest.raises(DatasetValidationError, match="dataset_name"):
        prepare_external_manifest(path, tmp_path / "output", "doi:example/cohort")


def test_external_manifest_rejects_mixed_dataset_names(tmp_path: Path) -> None:
    manifest = base_manifest()
    manifest.loc[1, "dataset_name"] = "another-cohort"
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    with pytest.raises(DatasetValidationError, match="exactly one dataset_name"):
        prepare_external_manifest(path, tmp_path / "output", "doi:example/cohort")


def test_external_manifest_rejects_null_person_id(tmp_path: Path) -> None:
    manifest = base_manifest()
    manifest.loc[0, "person_id"] = None
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    with pytest.raises(DatasetValidationError, match="cannot be null"):
        prepare_external_manifest(path, tmp_path / "output", "doi:example/cohort")


def test_external_manifest_rejects_conflicting_labels_for_person(tmp_path: Path) -> None:
    manifest = base_manifest()
    manifest["person_id"] = "same-person"
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    with pytest.raises(DatasetValidationError, match="conflicting labels"):
        prepare_external_manifest(path, tmp_path / "output", "doi:example/cohort")


def test_external_preparation_records_name_hash_source_and_no_extra_features(
    tmp_path: Path,
) -> None:
    cv2.imwrite(str(tmp_path / "control.png"), synthetic_eye(34)[..., ::-1])
    cv2.imwrite(str(tmp_path / "dm2.png"), synthetic_eye(42)[..., ::-1])
    path = tmp_path / "manifest.csv"
    base_manifest().to_csv(path, index=False)

    dataset = prepare_external_manifest(
        path,
        tmp_path / "output",
        "doi:10.0000/example-independent-cohort",
    )
    loaded = IrisDataset.load(tmp_path / "output" / "dataset.npz")

    assert dataset.images.shape == (2, 201, 720, 3)
    assert dataset.metadata["dataset_name"] == "independent-clinical-cohort"
    assert len(dataset.metadata["dataset_sha256"]) == 64
    assert dataset.metadata["dataset_source"] == "doi:10.0000/example-independent-cohort"
    assert dataset.metadata["person_identity_status"] == PROVIDED_IDENTITY_STATUS
    assert dataset.metadata["clinical_label_status"] == "verified_dm2_control"
    assert dataset.metadata["diagnosis_sources"] == ["clinical_record"]
    assert all(len(value) == 64 for value in dataset.source_image_hashes)
    assert all(Path(value).is_absolute() for value in dataset.source_image_paths)
    assert len(dataset.metadata["source_manifest_sha256"]) == 64
    np.testing.assert_array_equal(loaded.dataset_names, dataset.dataset_names)
    np.testing.assert_array_equal(loaded.person_ids, dataset.person_ids)
    assert (tmp_path / "output" / "exclusions.json").exists()


def test_unverified_manifest_is_prepared_but_not_evaluation_ready(tmp_path: Path) -> None:
    cv2.imwrite(str(tmp_path / "control.png"), synthetic_eye(34)[..., ::-1])
    cv2.imwrite(str(tmp_path / "dm2.png"), synthetic_eye(42)[..., ::-1])
    manifest = base_manifest()
    manifest["diagnosis_verified"] = [True, False]
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    dataset = prepare_external_manifest(path, tmp_path / "output", "controlled cohort")

    assert dataset.metadata["clinical_label_status"] == "unverified_diabetic_vs_control"


def test_unknown_laterality_is_rejected_by_the_external_contract(tmp_path: Path) -> None:
    manifest = base_manifest()
    manifest["eye"] = ["L", "U"]
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    with pytest.raises(DatasetValidationError, match="L or R"):
        prepare_external_manifest(path, tmp_path / "output", "doi:example/cohort")


def test_feasibility_cohort_is_provisional_and_only_passes_the_feasibility_gate(
    tmp_path: Path,
) -> None:
    cv2.imwrite(str(tmp_path / "control.png"), synthetic_eye(34)[..., ::-1])
    cv2.imwrite(str(tmp_path / "dm2.png"), synthetic_eye(42)[..., ::-1])
    manifest = base_manifest()
    manifest["eye"] = ["L", "U"]
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)

    dataset = prepare_external_manifest(
        path, tmp_path / "output", "same source as the legacy archive", feasibility=True
    )

    assert dataset.metadata["dataset_role"] == "preliminary_feasibility"
    assert dataset.metadata["provisional_only"] is True
    assert dataset.metadata["unknown_eye_count"] == 1
    assert bool(dataset.diagnosis_verified.all())
    with pytest.raises(DatasetValidationError, match="provisional"):
        require_evaluation_basis(dataset)
    require_feasibility_basis(dataset)
    geometry = pd.read_csv(tmp_path / "output" / "segmentation.csv")
    assert geometry["sample_id"].tolist() == dataset.sample_ids.tolist()
    assert (geometry["iris_radius"] > geometry["pupil_radius"]).all()
