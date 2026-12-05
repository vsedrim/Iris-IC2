from __future__ import annotations

import numpy as np
import pytest

from iris_ic2.data import DatasetValidationError, IrisDataset

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
deep_module = pytest.importorskip("iris_ic2.deep")
build_deep_model = deep_module.build_deep_model
deep_transform_config = deep_module.deep_transform_config
derive_run_seed = deep_module.derive_run_seed
set_training_mode = deep_module.set_training_mode


@pytest.mark.parametrize("model_name", ["resnet50", "efficientnet_b0", "vit_b_16"])
def test_deep_model_has_binary_head_and_trainable_upper_layers(model_name: str) -> None:
    model, _, evaluation_transform = build_deep_model(model_name, pretrained=False)

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    frozen = [parameter for parameter in model.parameters() if not parameter.requires_grad]
    assert trainable
    assert frozen
    if model_name == "resnet50":
        assert model.fc.out_features == 2
    elif model_name == "efficientnet_b0":
        assert model.classifier[-1].out_features == 2
    else:
        assert model.heads.head.out_features == 2
    assert evaluation_transform is not None


def test_deep_model_names_match_ic2_protocol() -> None:
    assert deep_module.DEEP_MODEL_NAMES == ("resnet50", "efficientnet_b0", "vit_b_16")


def test_deep_run_seed_is_stable_and_independent_per_model() -> None:
    assert derive_run_seed(42, 0, "resnet50") == derive_run_seed(42, 0, "resnet50")
    assert derive_run_seed(42, 0, "resnet50") != derive_run_seed(
        42, 0, "efficientnet_b0"
    )
    assert derive_run_seed(42, 0, "resnet50") != derive_run_seed(42, 1, "resnet50")


def test_deep_transform_config_records_imagenet_preprocessing() -> None:
    config = deep_transform_config()

    assert config["training_source_variant"] == "original"
    assert config["image_size"] == 224
    assert config["normalization_mean"] == [0.485, 0.456, 0.406]
    assert config["normalization_std"] == [0.229, 0.224, 0.225]
    assert config["named_photometric_variants_used_for_evaluation_only"] is True


def test_color_jitter_is_applied_only_to_training_transform() -> None:
    _, training_transform, evaluation_transform = build_deep_model(
        "resnet50", pretrained=False
    )

    color_jitter_type = deep_module.transforms.ColorJitter
    assert any(
        isinstance(transform, color_jitter_type) for transform in training_transform.transforms
    )
    assert not any(
        isinstance(transform, color_jitter_type) for transform in evaluation_transform.transforms
    )


def test_frozen_batch_norm_stays_in_evaluation_mode() -> None:
    model, _, _ = build_deep_model("resnet50", pretrained=False)

    set_training_mode(model)

    assert model.bn1.training is False
    assert model.layer4[0].bn1.training is True


def unverified_cohort() -> IrisDataset:
    generator = np.random.default_rng(7)
    return IrisDataset(
        images=generator.integers(0, 256, size=(8, 16, 48, 3), dtype=np.uint8),
        labels=np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8),
        dataset_names=np.full(8, "current-base"),
        sample_ids=np.asarray([f"sample-{index}" for index in range(8)]),
        person_ids=np.asarray([f"person-{index}" for index in range(8)]),
        eyes=np.full(8, "U"),
        diagnosis_sources=np.full(8, "authors_spreadsheet"),
        diagnosis_verified=np.zeros(8, dtype=np.bool_),
        source_image_paths=np.asarray([f"image-{index}.jpg" for index in range(8)]),
        source_image_hashes=np.asarray([f"{index:064x}" for index in range(8)]),
        metadata={
            "dataset_name": "current-base",
            "dataset_sha256": "d" * 64,
            "dataset_source": "same source as the legacy archive",
            "dataset_role": "preliminary_feasibility",
            "provisional_only": True,
            "person_identity_status": "provided_in_manifest",
            "clinical_label_status": "unverified_diabetic_vs_control",
        },
    )


def run_tiny_evaluation(dataset: IrisDataset, feasibility: bool):
    return deep_module.evaluate_deep_models(
        dataset,
        model_names=("efficientnet_b0",),
        variants=("original",),
        seeds=(42,),
        n_splits=2,
        epochs=1,
        batch_size=4,
        learning_rate=1e-4,
        pretrained=False,
        device_name="cpu",
        feasibility=feasibility,
    )


def test_unverified_cohort_runs_only_as_a_stamped_feasibility_study() -> None:
    dataset = unverified_cohort()

    with pytest.raises(DatasetValidationError, match="clinically sourced"):
        run_tiny_evaluation(dataset, feasibility=False)
    result = run_tiny_evaluation(dataset, feasibility=True)

    assert len(result.metrics) == 2
    for table in (result.metrics, result.predictions, result.summary):
        assert set(table["evidence_level"]) == {"preliminary_feasibility"}


def test_feasibility_study_still_requires_person_identity() -> None:
    dataset = unverified_cohort()
    dataset.metadata["person_identity_status"] = "unverified_source_row_proxy"

    with pytest.raises(DatasetValidationError, match="real person identity"):
        run_tiny_evaluation(dataset, feasibility=True)
