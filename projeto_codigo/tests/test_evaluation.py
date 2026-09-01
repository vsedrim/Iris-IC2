from __future__ import annotations

import numpy as np
import pytest

from iris_ic2.data import DatasetValidationError, IrisDataset
from iris_ic2.evaluation import build_model, create_grouped_folds, evaluate_feature_tables
from iris_ic2.features import FeatureTable


def grouped_dataset() -> IrisDataset:
    person_ids = np.repeat([f"person-{index:02d}" for index in range(20)], 2)
    labels = np.repeat([0] * 10 + [1] * 10, 2).astype(np.uint8)
    images = np.zeros((40, 4, 4, 3), dtype=np.uint8)
    for index in range(len(images)):
        images[index] = index
    return IrisDataset(
        images=images,
        labels=labels,
        dataset_names=np.full(40, "external-cohort"),
        sample_ids=np.asarray([f"sample-{index:02d}" for index in range(40)]),
        person_ids=person_ids,
        eyes=np.tile(["L", "R"], 20),
        diagnosis_sources=np.full(40, "clinical_record"),
        diagnosis_verified=np.ones(40, dtype=np.bool_),
        source_image_paths=np.asarray([f"image-{index}.png" for index in range(40)]),
        source_image_hashes=np.asarray([f"{index:064x}" for index in range(40)]),
        metadata={
            "dataset_name": "external-cohort",
            "dataset_sha256": "c" * 64,
            "dataset_source": "doi:example/external",
            "person_identity_status": "provided_in_manifest",
            "clinical_label_status": "verified_dm2_control",
        },
    )


def feature_tables(dataset: IrisDataset) -> dict[str, FeatureTable]:
    person_signal = np.repeat(np.arange(20), 2).astype(np.float32)
    values = np.column_stack(
        [dataset.labels * 4 + person_signal / 100, person_signal]
    ).astype(np.float32)
    common = {
        "names": np.asarray(["classic_signal", "color_index"]),
        "groups": np.asarray(["classic", "color"]),
        "sample_ids": dataset.sample_ids,
    }
    return {
        "original": FeatureTable(values=values, variant="original", **common),
        "brightness_low": FeatureTable(
            values=values + np.asarray([0.05, 0], dtype=np.float32),
            variant="brightness_low",
            **common,
        ),
    }


def test_grouped_folds_never_share_people() -> None:
    dataset = grouped_dataset()

    folds, assignments = create_grouped_folds(
        dataset.labels, dataset.person_ids, dataset.sample_ids, n_splits=5, seed=42
    )

    assert len(folds) == 5
    assert len(assignments) == len(dataset.images)
    for train_indices, test_indices in folds:
        assert not (set(dataset.person_ids[train_indices]) & set(dataset.person_ids[test_indices]))


def test_evaluation_reports_metrics_dataset_identity_and_color_baseline() -> None:
    dataset = grouped_dataset()

    result = evaluate_feature_tables(
        dataset,
        feature_tables(dataset),
        model_names=("logistic_regression",),
        feature_sets=("all", "classic", "color", "classic+color"),
        seeds=(42,),
        n_splits=5,
    )

    assert len(result.metrics) == 40
    assert set(result.metrics["variant"]) == {"original", "brightness_low"}
    assert set(result.metrics["feature_set"]) == {
        "all",
        "classic",
        "color",
        "classic+color",
    }
    assert set(result.metrics["dataset_name"]) == {"external-cohort"}
    assert set(result.metrics["dataset_sha256"]) == {"c" * 64}
    for metric in ("accuracy", "sensitivity", "specificity", "precision", "f1"):
        assert result.metrics[metric].between(0, 1).all()
        assert f"{metric}_mean" in result.summary
        assert f"{metric}_std" in result.summary


def test_evaluation_rejects_dataset_without_real_person_identity() -> None:
    dataset = grouped_dataset()
    dataset.metadata["person_identity_status"] = "unverified_source_row_proxy"

    with pytest.raises(DatasetValidationError, match="real person identity"):
        evaluate_feature_tables(
            dataset,
            feature_tables(dataset),
            model_names=("logistic_regression",),
            feature_sets=("all",),
            seeds=(42,),
            n_splits=5,
        )


def test_mlp_does_not_create_sample_level_internal_validation_split() -> None:
    model = build_model("mlp", 42)

    assert model[-1].early_stopping is False
