"""Audit the IC2 segmenter against reference geometry for the Farabi base.

For every photo of a manifest, the pupil and iris circles are measured with the package
(``locate_iris`` when the package has it, otherwise ``segment_iris``) and compared with circles
measured independently: the detector of the PGC III answers (starburst plus RANSAC, checked
by eye), stored as a JSON list of records with group, person, file, pupil_x, pupil_y,
pupil_r, iris_x, iris_y and iris_r at 1/``--reference-scale`` of the photo.

A photo agrees with the reference when the radius error and the centre error of both circles
are each within 10% of the reference iris radius. Only aggregate numbers are written.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import iris_ic2.preprocessing as preprocessing
from iris_ic2.data import DatasetValidationError

AGREEMENT_TOLERANCE = 0.10
CRITERIA = ("limbus_radius", "limbus_centre", "pupil_radius", "pupil_centre")


def photo_key(image_path: str) -> tuple[str, str, str]:
    parts = Path(image_path).parts
    return parts[-3], parts[-2], parts[-1]


def measure(image_path: str) -> dict[str, object]:
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return {"error": "image could not be read"}
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    try:
        if hasattr(preprocessing, "locate_iris"):
            result = preprocessing.locate_iris(rgb)
            try:
                preprocessing.validate_segmentation(result, rgb.shape[:2])
                passed = True
            except DatasetValidationError:
                passed = False
        else:
            result = preprocessing.segment_iris(rgb)
            passed = True
    except (DatasetValidationError, ValueError) as error:
        return {"error": str(error)}
    return {
        "passed": passed,
        "pupil": (result.pupil.x, result.pupil.y, result.pupil.radius),
        "iris": (result.iris.x, result.iris.y, result.iris.radius),
    }


def errors_against(reference: dict[str, float], measured: dict[str, object], scale: float) -> dict:
    iris_radius = reference["iris_r"] * scale
    pupil_x, pupil_y, pupil_radius = measured["pupil"]
    iris_x, iris_y, measured_iris_radius = measured["iris"]
    return {
        "limbus_radius": abs(measured_iris_radius - iris_radius) / iris_radius,
        "limbus_centre": float(
            np.hypot(iris_x - reference["iris_x"] * scale, iris_y - reference["iris_y"] * scale)
        )
        / iris_radius,
        "pupil_radius": abs(pupil_radius - reference["pupil_r"] * scale) / iris_radius,
        "pupil_centre": float(
            np.hypot(pupil_x - reference["pupil_x"] * scale, pupil_y - reference["pupil_y"] * scale)
        )
        / iris_radius,
    }


def agreement(rows: list[dict[str, float]]) -> dict[str, object]:
    if not rows:
        return {"photos": 0}
    table = pd.DataFrame(rows)
    within = table[list(CRITERIA)] <= AGREEMENT_TOLERANCE
    summary: dict[str, object] = {"photos": int(len(table))}
    for criterion in CRITERIA:
        summary[f"{criterion}_within_10_percent"] = round(float(within[criterion].mean()), 4)
        summary[f"{criterion}_median_error"] = round(float(table[criterion].median()), 4)
    summary["all_four_within_10_percent"] = round(float(within.all(axis=1).mean()), 4)
    summary["all_four_count"] = int(within.all(axis=1).sum())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-scale", type=float, default=4.0)
    parser.add_argument(
        "--skip-reference",
        nargs="*",
        default=[],
        metavar="GROUP/PERSON[/FILE]",
        help="Photos whose reference circles are known to be wrong and must not be compared",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    reference = {
        (record["group"], str(record["person"]), record["file"]): record
        for record in json.loads(args.reference.read_text(encoding="utf-8"))
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        measured = list(pool.map(measure, manifest["image_path"].tolist(), chunksize=4))

    located: list[dict[str, float]] = []
    passed: list[dict[str, float]] = []
    by_label = {
        int(label): {"photos": 0, "located": 0, "passed_quality_controls": 0}
        for label in sorted(manifest["label"].unique())
    }
    without_reference = 0
    for image_path, label, result in zip(
        manifest["image_path"], manifest["label"], measured, strict=True
    ):
        counts = by_label[int(label)]
        counts["photos"] += 1
        if "error" in result:
            continue
        counts["located"] += 1
        counts["passed_quality_controls"] += int(bool(result["passed"]))
        group, person, name = photo_key(image_path)
        known_wrong = f"{group}/{person}" in args.skip_reference or (
            f"{group}/{person}/{name}" in args.skip_reference
        )
        if known_wrong or (group, person, name) not in reference:
            without_reference += 1
            continue
        row = errors_against(reference[(group, person, name)], result, args.reference_scale)
        row["label"] = int(label)
        located.append(row)
        if result["passed"]:
            passed.append(row)

    summary = {
        "package_function": "locate_iris"
        if hasattr(preprocessing, "locate_iris")
        else "segment_iris",
        "photos_in_manifest": int(len(manifest)),
        "photos_located": int(sum("error" not in result for result in measured)),
        "photos_passing_quality_controls": int(
            sum(bool(result.get("passed")) for result in measured)
        ),
        "located_photos_without_usable_reference": without_reference,
        "by_label": by_label,
        "agreement_all_located": agreement(located),
        "agreement_passing_quality_controls": agreement(passed),
        "agreement_passing_by_label": {
            str(label): agreement([row for row in passed if row["label"] == label])
            for label in by_label
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
