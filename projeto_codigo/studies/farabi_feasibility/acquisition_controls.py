"""Acquisition controls for the feasibility run on the Farabi base.

In this base the two groups were photographed in different months and with different camera
settings, so a classifier can score well without reading the iris. This script puts three
checks beside the deep-learning numbers. It reads the per-sample predictions and the fold
assignments written by ``iris-ic2 deep``, plus the EXIF of the photographs named in the
prepared manifest, and writes aggregate numbers only.

1. A model that never sees an image: logistic regression on the camera exposure alone
   (log2 of exposure time times ISO), trained and tested on the same person-grouped folds.
2. The deep predictions read by acquisition period: specificity among controls photographed
   in the months of the cases against the other controls, and the same for sensitivity.
3. The deep predictions inside each camera setting shared by enough photos of both groups.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iris_ic2.evaluation import METRIC_COLUMNS, classification_metrics

EXIF_IFD = 0x8769
EXPOSURE_TIME, ISO_SPEED, DATE_ORIGINAL = 0x829A, 0x8827, 0x9003
MIN_PHOTOS_PER_CLASS_IN_SETTING = 15


def read_acquisition(image_path: str) -> dict[str, object]:
    with Image.open(image_path) as image:
        detail = image.getexif().get_ifd(EXIF_IFD)
    iso = detail.get(ISO_SPEED)
    if isinstance(iso, tuple):
        iso = iso[0]
    exposure_time = detail.get(EXPOSURE_TIME)
    taken = str(detail.get(DATE_ORIGINAL, ""))
    return {
        "exposure_time": float(exposure_time) if exposure_time else np.nan,
        "iso": float(iso) if iso else np.nan,
        "month": taken[:7].replace(":", "-") if len(taken) >= 7 else "",
    }


def mean_and_std(values: pd.Series) -> dict[str, float | None]:
    spread = float(values.std()) if len(values) > 1 else None
    return {
        "mean": round(float(values.mean()), 4),
        "std": None if spread is None else round(spread, 4),
    }


def exposure_only_baseline(samples: pd.DataFrame, folds: pd.DataFrame) -> dict[str, object]:
    """Same folds as the deep run; the only input is the camera exposure."""
    usable = samples.dropna(subset=["log2_exposure"]).set_index("sample_id")
    rows = []
    for (seed, _), test in folds.groupby(["seed", "fold"]):
        test_samples = set(test["sample_id"])
        seed_samples = folds.loc[folds["seed"] == seed, "sample_id"]
        test_ids = [sample for sample in test["sample_id"] if sample in usable.index]
        train_ids = [
            sample
            for sample in seed_samples
            if sample in usable.index and sample not in test_samples
        ]
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
        model.fit(usable.loc[train_ids, ["log2_exposure"]], usable.loc[train_ids, "label"])
        predicted = model.predict(usable.loc[test_ids, ["log2_exposure"]])
        rows.append(classification_metrics(usable.loc[test_ids, "label"].to_numpy(), predicted))
    table = pd.DataFrame(rows)
    return {
        "evaluations": int(len(table)),
        "samples_with_exposure": int(len(usable)),
        **{metric: mean_and_std(table[metric]) for metric in METRIC_COLUMNS},
    }


def rate(frame: pd.DataFrame, label: int) -> dict[str, object]:
    """Share of correct predictions among samples of one class, averaged over seeds."""
    subset = frame[frame["label"] == label]
    if subset.empty:
        return {"photos": 0}
    correct = subset.assign(correct=subset["prediction"] == label)
    per_seed = correct.groupby("seed")["correct"].mean()
    return {
        "photos": int(subset["sample_id"].nunique()),
        "people": int(subset["person_id"].nunique()),
        **mean_and_std(per_seed),
    }


def read_by_stratum(predictions: pd.DataFrame, mask: pd.Series) -> dict[str, object]:
    inside, outside = predictions[mask], predictions[~mask]
    return {
        "inside": {"specificity": rate(inside, 0), "sensitivity": rate(inside, 1)},
        "outside": {"specificity": rate(outside, 0), "sensitivity": rate(outside, 1)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepared-manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--fold-assignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case-months",
        nargs="+",
        required=True,
        help="Months (YYYY-MM) in which most photos of the cases were taken",
    )
    args = parser.parse_args()

    samples = pd.read_csv(args.prepared_manifest)[["sample_id", "image_path", "person_id", "label"]]
    acquisition = pd.DataFrame([read_acquisition(path) for path in samples["image_path"]])
    samples = pd.concat([samples.drop(columns="image_path"), acquisition], axis=1)
    samples["log2_exposure"] = np.log2(samples["exposure_time"] * samples["iso"])
    samples["case_period"] = samples["month"].isin(args.case_months)
    samples["setting"] = (
        "ISO "
        + samples["iso"].round().astype("Int64").astype(str)
        + ", 1/"
        + (1.0 / samples["exposure_time"]).round().astype("Int64").astype(str)
        + " s"
    )

    folds = pd.read_csv(args.fold_assignments)
    predictions = pd.read_csv(args.predictions)
    predictions = predictions[predictions["variant"] == "original"].merge(
        samples[["sample_id", "case_period", "month", "setting"]], on="sample_id", how="left"
    )

    shared_settings = [
        setting
        for setting, group in samples.groupby("setting")
        if group["label"].value_counts().reindex([0, 1], fill_value=0).min()
        >= MIN_PHOTOS_PER_CLASS_IN_SETTING
    ]
    months = samples.groupby(["month", "label"]).size().unstack(fill_value=0)
    summary: dict[str, object] = {
        "photos": int(len(samples)),
        "photos_without_exif_date": int((samples["month"] == "").sum()),
        "case_months": args.case_months,
        "photos_by_month_and_label": {
            month: {str(label): int(count) for label, count in row.items()}
            for month, row in months.iterrows()
        },
        "photos_by_setting_and_label": {
            setting: {
                str(label): int(count)
                for label, count in group["label"]
                .value_counts()
                .reindex([0, 1], fill_value=0)
                .items()
            }
            for setting, group in samples.groupby("setting")
        },
        "exposure_only_baseline": exposure_only_baseline(samples, folds),
        "deep_models": {},
    }
    for model, frame in predictions.groupby("model"):
        dated = frame[frame["month"] != ""]
        summary["deep_models"][model] = {
            "all_photos": {"specificity": rate(frame, 0), "sensitivity": rate(frame, 1)},
            "by_case_period": read_by_stratum(dated, dated["case_period"]),
            "inside_shared_camera_settings": {
                setting: {
                    "specificity": rate(frame[frame["setting"] == setting], 0),
                    "sensitivity": rate(frame[frame["setting"] == setting], 1),
                }
                for setting in shared_settings
            },
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
