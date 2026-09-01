from __future__ import annotations

import pytest

from iris_ic2.cli import DEEP_MODEL_NAMES, build_parser
from iris_ic2.features import FEATURE_GROUPS


def test_cli_exposes_required_commands() -> None:
    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if action.dest == "command"
    )

    assert set(subparsers_action.choices) == {
        "prepare",
        "prepare-external",
        "extract",
        "evaluate",
        "deep",
    }


def test_cli_defaults_to_ic2_feature_and_deep_model_sets() -> None:
    parser = build_parser()

    extract_args = parser.parse_args(
        ["extract", "--dataset", "dataset.npz", "--output", "features"]
    )
    deep_args = parser.parse_args(
        ["deep", "--dataset", "dataset.npz", "--output", "results"]
    )

    assert tuple(extract_args.feature_groups) == FEATURE_GROUPS == ("classic", "color")
    assert tuple(deep_args.models) == DEEP_MODEL_NAMES == (
        "resnet50",
        "efficientnet_b0",
        "vit_b_16",
    )
    assert deep_args.no_pretrained is False


def test_prepare_external_requires_dataset_source() -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(
            ["prepare-external", "--manifest", "manifest.csv", "--output", "data"]
        )
