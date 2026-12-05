from __future__ import annotations

import argparse
from pathlib import Path

from iris_ic2 import __version__
from iris_ic2.data import prepare_legacy_archive
from iris_ic2.evaluation import MODEL_NAMES, run_classical_evaluation
from iris_ic2.features import FEATURE_GROUPS, PHOTOMETRIC_VARIANTS, extract_and_save_variants
from iris_ic2.preprocessing import prepare_external_manifest

DEEP_MODEL_NAMES = ("resnet50", "efficientnet_b0", "vit_b_16")


def prepare_command(args: argparse.Namespace) -> None:
    dataset = prepare_legacy_archive(
        args.archive,
        args.output,
        args.layout,
        acknowledge_unverified_metadata=args.acknowledge_unverified_legacy_metadata,
    )
    print(
        f"Provisionally prepared {len(dataset.images)} legacy samples in {args.output}; "
        "evaluation remains blocked because real person identity is unavailable"
    )


def prepare_external_command(args: argparse.Namespace) -> None:
    dataset = prepare_external_manifest(
        args.manifest, args.output, args.dataset_source, feasibility=args.feasibility
    )
    print(
        f"Prepared {len(dataset.images)} samples from {dataset.metadata['dataset_name']} "
        f"({dataset.metadata['dataset_sha256']}) in {args.output}"
    )
    if args.feasibility:
        print("Provisional cohort: only the feasibility mode of the evaluation accepts it")


def extract_command(args: argparse.Namespace) -> None:
    paths = extract_and_save_variants(
        args.dataset,
        args.output,
        tuple(args.feature_groups),
        tuple(args.variants),
    )
    print(f"Wrote {len(paths)} feature matrices to {args.output}")


def evaluate_command(args: argparse.Namespace) -> None:
    result = run_classical_evaluation(
        args.dataset,
        args.features,
        args.output,
        tuple(args.models),
        tuple(args.feature_sets),
        tuple(args.variants),
        tuple(args.seeds),
        args.folds,
    )
    print(f"Wrote {len(result.metrics)} fold-level evaluations to {args.output}")


def deep_command(args: argparse.Namespace) -> None:
    try:
        from iris_ic2.deep import run_deep_evaluation
    except ImportError as error:
        message = "Install deep-learning dependencies with: pip install -e '.[deep]'"
        raise SystemExit(message) from error
    result = run_deep_evaluation(
        args.dataset,
        args.output,
        tuple(args.models),
        tuple(args.variants),
        tuple(args.seeds),
        args.folds,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        not args.no_pretrained,
        args.device,
        args.feasibility,
    )
    label = "feasibility (preliminary)" if args.feasibility else "deep"
    print(f"Wrote {len(result.metrics)} {label} fold-level evaluations to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iris-ic2",
        description="Run external-validation experiments with recorded cohort provenance.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Provisionally convert the unverified legacy archive without enabling evaluation",
    )
    prepare_parser.add_argument("--archive", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument(
        "--layout",
        choices=["personBase", "personBase_invert"],
        default="personBase_invert",
    )
    prepare_parser.add_argument(
        "--acknowledge-unverified-legacy-metadata",
        action="store_true",
        help="Acknowledge that source identity and DM2 subtype cannot be verified",
    )
    prepare_parser.set_defaults(handler=prepare_command)

    external_parser = subparsers.add_parser(
        "prepare-external",
        help="Segment and normalize an independent clinically labeled image manifest",
    )
    external_parser.add_argument("--manifest", type=Path, required=True)
    external_parser.add_argument("--output", type=Path, required=True)
    external_parser.add_argument(
        "--dataset-source",
        required=True,
        help="Dataset citation, DOI, URL, or controlled-cohort source identifier",
    )
    external_parser.add_argument(
        "--feasibility",
        action="store_true",
        help=(
            "Prepare a cohort that cannot meet the external-validation contract (eye may be U); "
            "the output is marked provisional"
        ),
    )
    external_parser.set_defaults(handler=prepare_external_command)

    extract_parser = subparsers.add_parser(
        "extract", help="Extract classic baseline and/or HSV/LAB color descriptors"
    )
    extract_parser.add_argument("--dataset", type=Path, required=True)
    extract_parser.add_argument("--output", type=Path, required=True)
    extract_parser.add_argument(
        "--feature-groups",
        nargs="+",
        choices=FEATURE_GROUPS,
        default=list(FEATURE_GROUPS),
    )
    extract_parser.add_argument(
        "--variants",
        nargs="+",
        choices=PHOTOMETRIC_VARIANTS,
        default=["original"],
    )
    extract_parser.set_defaults(handler=extract_command)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Run person-grouped classical baseline evaluation for a verified cohort",
    )
    evaluate_parser.add_argument("--dataset", type=Path, required=True)
    evaluate_parser.add_argument("--features", type=Path, required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)
    evaluate_parser.add_argument(
        "--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES)
    )
    evaluate_parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=["all", "classic", "color", "classic+color"],
        help="Use classic, color, all, or a '+' combination",
    )
    evaluate_parser.add_argument(
        "--variants", nargs="+", choices=PHOTOMETRIC_VARIANTS, default=["original"]
    )
    evaluate_parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2025])
    evaluate_parser.add_argument("--folds", type=int, default=5)
    evaluate_parser.set_defaults(handler=evaluate_command)

    deep_parser = subparsers.add_parser(
        "deep", help="Run person-grouped ImageNet transfer-learning evaluation"
    )
    deep_parser.add_argument("--dataset", type=Path, required=True)
    deep_parser.add_argument("--output", type=Path, required=True)
    deep_parser.add_argument(
        "--models",
        nargs="+",
        choices=DEEP_MODEL_NAMES,
        default=list(DEEP_MODEL_NAMES),
    )
    deep_parser.add_argument(
        "--variants", nargs="+", choices=PHOTOMETRIC_VARIANTS, default=["original"]
    )
    deep_parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2025])
    deep_parser.add_argument("--folds", type=int, default=5)
    deep_parser.add_argument("--epochs", type=int, default=10)
    deep_parser.add_argument("--batch-size", type=int, default=16)
    deep_parser.add_argument("--learning-rate", type=float, default=1e-4)
    deep_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    deep_parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet initialization for smoke tests or ablation only",
    )
    deep_parser.add_argument(
        "--feasibility",
        action="store_true",
        help=(
            "Run a clearly labelled feasibility study on a cohort without verified labels; "
            "person identity is still required and every output is stamped as preliminary"
        ),
    )
    deep_parser.set_defaults(handler=deep_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)
