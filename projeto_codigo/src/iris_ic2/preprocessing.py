from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from iris_ic2.data import (
    EXTERNAL_VALIDATION_ROLE,
    FEASIBILITY_ROLE,
    PROVIDED_IDENTITY_STATUS,
    UNKNOWN_EYE,
    UNVERIFIED_CLINICAL_LABEL_STATUS,
    VERIFIED_CLINICAL_LABEL_STATUS,
    DatasetValidationError,
    IrisDataset,
    dataset_fingerprint,
    sha256_file,
)

MIN_SEGMENTATION_QUALITY = 0.30
MIN_ANNULUS_WIDTH_PIXELS = 3.0

# Segmentation runs on a reduced copy of the photograph, so its radii, blurs and thresholds
# mean the same thing whatever the camera resolution; circles are mapped back afterwards.
WORKING_MAX_SIDE = 640
COARSE_MAX_SIDE = 240
# Limbus: only the lateral arcs are read, because the lids cover the top and the bottom.
LIMBUS_HALF_ARC = np.deg2rad(40.0)
# Reflections of the light source: saturated blobs smaller than this fraction of the image.
HIGHLIGHT_LEVEL = 200
HIGHLIGHT_MAX_EXTENT = 0.08
HIGHLIGHT_GLOW = 1.25
# Pupil, in units of the iris radius. The top quarter of the circle is not read (upper lid).
PUPIL_MIN_RADIUS = 0.12
PUPIL_MAX_EXTENT = 0.90
PUPIL_CENTER_REACH = 0.18
PUPIL_ARC = (np.deg2rad(-45.0), np.deg2rad(225.0))
PUPIL_SECTORS = 6
PUPIL_MIN_SECTORS = 4
PUPIL_INNERMOST_FRACTION = 0.5
PUPIL_CHROMA_WEIGHT = 2.0
# Edge contrast, in grey levels on the working copy, at which quality reaches the minimum.
MIN_LIMBUS_STEP = 12.0
MIN_PUPIL_STEP = 20.0
REQUIRED_MANIFEST_COLUMNS = (
    "dataset_name",
    "sample_id",
    "image_path",
    "person_id",
    "label",
    "eye",
    "diagnosis_source",
    "diagnosis_verified",
)


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class SegmentationResult:
    pupil: Circle
    iris: Circle
    pupil_contour: np.ndarray
    iris_contour: np.ndarray
    quality: float


def _circle_contour(circle: Circle, point_count: int = 720) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, point_count, endpoint=False)
    points = np.column_stack(
        [circle.x + circle.radius * np.cos(angles), circle.y + circle.radius * np.sin(angles)]
    )
    return points.astype(np.float32).reshape(-1, 1, 2)


def _resize_to_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = max(height, width) / max_side
    if scale <= 1.0:
        return image, 1.0
    size = (max(1, int(round(width / scale))), max(1, int(round(height / scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def _arc_values(
    image: np.ndarray,
    centers_x: np.ndarray,
    center_y: float,
    radii: np.ndarray,
    angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample arcs for every (centre x, radius): values (..., angles[, channels]), in-image mask."""
    height, width = image.shape[:2]
    x = np.rint(
        centers_x[:, None, None] + radii[None, :, None] * np.cos(angles)[None, None, :]
    ).astype(np.intp)
    y = np.rint(center_y + radii[None, :, None] * np.sin(angles)[None, None, :]).astype(np.intp)
    y = np.broadcast_to(y, x.shape)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return image[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)], inside


def _arc_means(
    image: np.ndarray,
    centers_x: np.ndarray,
    center_y: float,
    radii: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    """Mean intensity on an arc; NaN when more than a fifth of the arc leaves the image."""
    values, inside = _arc_values(image, centers_x, center_y, radii, angles)
    means = values.mean(axis=2)
    means[inside.mean(axis=2) < 0.8] = np.nan
    return means


def _outward_step(profile: np.ndarray, lag: int) -> np.ndarray:
    """Intensity gained when crossing each radius outwards (axis 1 is the radius)."""
    step = np.full(profile.shape, np.nan, dtype=np.float32)
    step[:, lag:-lag] = profile[:, 2 * lag :] - profile[:, : -2 * lag]
    return step


def _small_bright_blobs(brightness: np.ndarray, region: np.ndarray | None) -> np.ndarray:
    """Saturated blobs small enough to be reflections of the light source; label 0 is empty."""
    saturated = brightness >= HIGHLIGHT_LEVEL
    if region is not None:
        saturated &= region
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        saturated.astype(np.uint8), connectivity=8
    )
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    small = extent <= HIGHLIGHT_MAX_EXTENT * max(brightness.shape)
    small[0] = False
    return np.where(small[labels], extent[labels], 0)


def _search_limbus(
    channel: np.ndarray,
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    radii: np.ndarray,
    lag: int,
    samples_per_side: int,
) -> tuple[float, Circle | None]:
    """Strongest dark-to-bright step present on both lateral arcs (Daugman's operator)."""
    right = np.linspace(-LIMBUS_HALF_ARC, LIMBUS_HALF_ARC, samples_per_side)
    left = right + np.pi
    best_score: float = -np.inf
    best_circle: Circle | None = None
    for center_y in centers_y:
        step_right = _outward_step(_arc_means(channel, centers_x, center_y, radii, right), lag)
        step_left = _outward_step(_arc_means(channel, centers_x, center_y, radii, left), lag)
        score = np.minimum(step_right, step_left)
        score = np.where(np.isnan(score), -np.inf, score)
        column, row = divmod(int(np.argmax(score)), score.shape[1])
        if score[column, row] > best_score:
            best_score = float(score[column, row])
            best_circle = Circle(float(centers_x[column]), float(center_y), float(radii[row]))
    return best_score, best_circle


def _detect_iris(work_rgb: np.ndarray) -> tuple[Circle, float]:
    """Iris outer boundary on the working copy: coarse grid search, then local refinement.

    The search reads the minimum over the colour channels, in which the sclera is the only
    bright tissue whatever the iris colour.
    """
    blobs = _small_bright_blobs(work_rgb.min(axis=2), None)
    if blobs.any():
        margin = max(3, int(round(0.03 * max(work_rgb.shape[:2]))) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))
        mask = cv2.dilate((blobs > 0).astype(np.uint8), kernel)
        work_rgb = cv2.inpaint(work_rgb, mask, 5, cv2.INPAINT_TELEA)
    sclera = work_rgb.min(axis=2)

    coarse, coarse_scale = _resize_to_max_side(sclera, COARSE_MAX_SIDE)
    coarse = cv2.GaussianBlur(coarse.astype(np.float32), (0, 0), 1.5)
    height, width = coarse.shape
    longest = max(height, width)
    _, circle = _search_limbus(
        coarse,
        np.arange(0.2 * width, 0.8 * width, 2.0),
        np.arange(0.2 * height, 0.8 * height, 2.0),
        np.arange(0.10 * longest, 0.48 * longest, 1.0),
        lag=2,
        samples_per_side=16,
    )
    if circle is None:
        raise DatasetValidationError("iris search found no lateral dark-to-bright boundary")

    fine = cv2.GaussianBlur(sclera.astype(np.float32), (0, 0), 2.0)
    x, y, radius = (value * coarse_scale for value in (circle.x, circle.y, circle.radius))
    reach = 2.5 * coarse_scale
    score, refined = _search_limbus(
        fine,
        np.arange(x - reach, x + reach + 0.5, 1.0),
        np.arange(y - reach, y + reach + 0.5, 1.0),
        np.arange(0.88 * radius, 1.12 * radius, 0.5),
        lag=4,
        samples_per_side=40,
    )
    if refined is None:
        raise DatasetValidationError("iris boundary could not be refined inside the image")
    return refined, score


def _innermost_strong_radius(envelope: np.ndarray) -> int:
    """Index of the innermost local maximum reaching a fraction of the strongest edge.

    The pupil margin is the innermost circular edge. The collarette or a pale outer zone of
    the iris can be sharper; without this rule they would be taken for the pupil.
    """
    padded = np.concatenate([envelope[:1], envelope, envelope[-1:]])
    smooth = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    top = float(smooth.max())
    for index in range(1, smooth.size - 1):
        if (
            smooth[index] >= PUPIL_INNERMOST_FRACTION * top
            and smooth[index] >= smooth[index - 1]
            and smooth[index] >= smooth[index + 1]
        ):
            return index
    return int(np.argmax(smooth))


def _search_pupil(
    features: np.ndarray,
    ignore: np.ndarray,
    iris: Circle,
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    radii: np.ndarray,
    lag: int,
    samples_per_sector: int,
    innermost: bool,
) -> tuple[float, Circle | None]:
    """Circular edge inside the iris: for each radius the best centre, then the radius.

    ``features`` holds R, G, B and chroma. A dark pupil brightens outwards in every channel.
    An opaque (cataract) pupil is grey and can be brighter than a brown iris, but it is less
    colourful, so chroma rises outwards. The edge must be present all around: the arc is cut
    into sectors and a circle scores as its weakest sector, so a circle that only crosses the
    pupil margin scores nothing. Pixels in ``ignore`` (reflections and their glow) are never
    read, and a sector made mostly of them is dropped.
    """
    if radii.size <= 2 * lag:
        return -np.inf, None
    angles = np.linspace(
        PUPIL_ARC[0], PUPIL_ARC[1], PUPIL_SECTORS * samples_per_sector, endpoint=False
    )
    weights = (~ignore).astype(np.float32)
    cube = np.full((centers_y.size, centers_x.size, radii.size), -np.inf, dtype=np.float32)
    for row, center_y in enumerate(centers_y):
        values, inside = _arc_values(features, centers_x, center_y, radii, angles)
        usable, _ = _arc_values(weights, centers_x, center_y, radii, angles)
        usable = usable * inside
        sector_shape = values.shape[:2] + (PUPIL_SECTORS, samples_per_sector)
        counts = usable.reshape(sector_shape).sum(axis=3)
        sums = (values * usable[..., None]).reshape((*sector_shape, values.shape[-1])).sum(axis=3)
        means = sums / np.maximum(counts, 1.0)[..., None]
        means[counts < 0.5 * samples_per_sector] = np.nan
        step = np.full(means.shape, np.nan, dtype=np.float32)
        step[:, lag:-lag] = means[:, 2 * lag :] - means[:, : -2 * lag]
        sector_score = np.maximum(step[..., :3].sum(axis=3), PUPIL_CHROMA_WEIGHT * step[..., 3])
        valid = np.isfinite(sector_score)
        score = np.where(valid, sector_score, np.inf).min(axis=2)
        score[valid.sum(axis=2) < PUPIL_MIN_SECTORS] = -np.inf
        offset = np.hypot(centers_x - iris.x, center_y - iris.y)
        score[offset[:, None] + radii[None, :] > PUPIL_MAX_EXTENT * iris.radius] = -np.inf
        cube[row] = score

    flat = cube.reshape(-1, radii.size)
    envelope = flat.max(axis=0)
    finite = np.isfinite(envelope)
    if not finite.any():
        return -np.inf, None
    envelope = np.where(finite, envelope, envelope[finite].min())
    index = _innermost_strong_radius(envelope) if innermost else int(np.argmax(envelope))
    row, column = divmod(int(np.argmax(flat[:, index])), centers_x.size)
    circle = Circle(float(centers_x[column]), float(centers_y[row]), float(radii[index]))
    return float(flat[:, index].max()), circle


def _pupil_features(work_rgb: np.ndarray) -> np.ndarray:
    rgb = work_rgb.astype(np.float32)
    return np.dstack([rgb, rgb.max(axis=2) - rgb.min(axis=2)])


def _detect_pupil(work_rgb: np.ndarray, iris: Circle) -> tuple[Circle, float]:
    """Pupil inside the iris disc on the working copy: coarse search, then local refinement."""
    height, width = work_rgb.shape[:2]
    grid_y, grid_x = np.ogrid[:height, :width]
    disc = np.hypot(grid_x - iris.x, grid_y - iris.y) <= iris.radius
    blobs = _small_bright_blobs(work_rgb.min(axis=2), disc)
    ignore = np.zeros((height, width), dtype=bool)
    if blobs.any():
        # The glow around a reflection is about as wide as its saturated core.
        largest = HIGHLIGHT_MAX_EXTENT * max(height, width)
        margin = int(np.clip(HIGHLIGHT_GLOW * blobs.max(), 4, largest))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        ignore = cv2.dilate((blobs > 0).astype(np.uint8), kernel).astype(bool)

    coarse_rgb, coarse_scale = _resize_to_max_side(work_rgb, COARSE_MAX_SIDE)
    coarse_ignore = cv2.resize(
        ignore.astype(np.uint8),
        (coarse_rgb.shape[1], coarse_rgb.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    coarse = cv2.GaussianBlur(_pupil_features(coarse_rgb), (0, 0), 1.0)
    coarse_iris = Circle(iris.x / coarse_scale, iris.y / coarse_scale, iris.radius / coarse_scale)
    reach = PUPIL_CENTER_REACH * coarse_iris.radius
    coarse_radii = np.arange(
        PUPIL_MIN_RADIUS * coarse_iris.radius, PUPIL_MAX_EXTENT * coarse_iris.radius, 1.0
    )
    _, circle = _search_pupil(
        coarse,
        coarse_ignore,
        coarse_iris,
        np.arange(coarse_iris.x - reach, coarse_iris.x + reach + 0.5, 1.0),
        np.arange(coarse_iris.y - reach, coarse_iris.y + reach + 0.5, 1.0),
        coarse_radii,
        lag=2,
        samples_per_sector=6,
        innermost=True,
    )
    if circle is None:
        raise DatasetValidationError("pupil search found no circular edge inside the iris")

    fine = cv2.GaussianBlur(_pupil_features(work_rgb), (0, 0), 1.5)
    x, y, radius = (value * coarse_scale for value in (circle.x, circle.y, circle.radius))
    reach = 2.0 * coarse_scale
    score, refined = _search_pupil(
        fine,
        ignore,
        iris,
        np.arange(x - reach, x + reach + 0.5, 1.0),
        np.arange(y - reach, y + reach + 0.5, 1.0),
        np.arange(max(3.0, 0.85 * radius), 1.15 * radius, 0.5),
        lag=3,
        samples_per_sector=16,
        innermost=False,
    )
    if refined is None:
        raise DatasetValidationError("pupil boundary could not be refined inside the iris")
    return refined, score


def _to_source_pixels(circle: Circle, scale: float) -> Circle:
    """Map a circle from the working copy back to pixel coordinates of the photograph."""
    return Circle(
        (circle.x + 0.5) * scale - 0.5, (circle.y + 0.5) * scale - 0.5, circle.radius * scale
    )


def locate_iris(image_rgb: np.ndarray) -> SegmentationResult:
    """Measure the pupil and iris circles without applying the quality controls.

    ``segment_iris`` is this measurement followed by ``validate_segmentation``. Auditing the
    detector against reference geometry needs the circles of rejected photographs too.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise DatasetValidationError("raw image must be an RGB uint8 array")
    work, scale = _resize_to_max_side(image_rgb, WORKING_MAX_SIDE)
    work_iris, limbus_step = _detect_iris(work)
    work_pupil, pupil_step = _detect_pupil(work, work_iris)
    pupil = _to_source_pixels(work_pupil, scale)
    iris = _to_source_pixels(work_iris, scale)
    quality = MIN_SEGMENTATION_QUALITY * min(
        limbus_step / MIN_LIMBUS_STEP, pupil_step / MIN_PUPIL_STEP
    )
    return SegmentationResult(
        pupil=pupil,
        iris=iris,
        pupil_contour=_circle_contour(pupil),
        iris_contour=_circle_contour(iris),
        quality=float(np.clip(quality, 0.0, 1.0)),
    )


def segment_iris(image_rgb: np.ndarray) -> SegmentationResult:
    segmentation = locate_iris(image_rgb)
    validate_segmentation(segmentation, image_rgb.shape[:2])
    return segmentation


def rubber_sheet_normalize(
    image_rgb: np.ndarray,
    segmentation: SegmentationResult,
    output_shape: tuple[int, int] = (201, 720),
) -> np.ndarray:
    validate_segmentation(segmentation, image_rgb.shape[:2])
    radial_count, angular_count = output_shape
    angles = np.linspace(0, 2 * np.pi, angular_count, endpoint=False, dtype=np.float32)
    radial = np.linspace(0, 1, radial_count, dtype=np.float32)[:, None]
    pupil_radii = _contour_radius_profile(
        segmentation.pupil_contour, segmentation.pupil, angles
    )
    iris_radii = _contour_radius_profile(
        segmentation.iris_contour, segmentation.iris, angles
    )
    pupil_x = segmentation.pupil.x + pupil_radii * np.cos(angles)
    pupil_y = segmentation.pupil.y + pupil_radii * np.sin(angles)
    iris_x = segmentation.iris.x + iris_radii * np.cos(angles)
    iris_y = segmentation.iris.y + iris_radii * np.sin(angles)
    map_x = (1.0 - radial) * pupil_x + radial * iris_x
    map_y = (1.0 - radial) * pupil_y + radial * iris_y
    return cv2.remap(
        image_rgb,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def validate_segmentation(
    segmentation: SegmentationResult, image_shape: tuple[int, int]
) -> None:
    if segmentation.quality < MIN_SEGMENTATION_QUALITY:
        raise DatasetValidationError(
            f"segmentation quality {segmentation.quality:.3f} is below "
            f"{MIN_SEGMENTATION_QUALITY:.3f}"
        )
    if segmentation.pupil.radius <= 0 or segmentation.iris.radius <= segmentation.pupil.radius:
        raise DatasetValidationError("segmentation radii do not define an iris annulus")

    iris_contour = segmentation.iris_contour.astype(np.float32)
    pupil_points = segmentation.pupil_contour.reshape(-1, 2)
    outside_count = sum(
        cv2.pointPolygonTest(iris_contour, tuple(map(float, point)), False) < 0
        for point in pupil_points
    )
    if outside_count:
        raise DatasetValidationError(
            f"pupil contour crosses iris boundary at {outside_count} points"
        )

    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False, dtype=np.float32)
    pupil_radii = _contour_radius_profile(
        segmentation.pupil_contour, segmentation.pupil, angles
    )
    iris_radii = _contour_radius_profile(
        segmentation.iris_contour, segmentation.iris, angles
    )
    pupil_points_angular = np.column_stack(
        [
            segmentation.pupil.x + pupil_radii * np.cos(angles),
            segmentation.pupil.y + pupil_radii * np.sin(angles),
        ]
    )
    iris_points_angular = np.column_stack(
        [
            segmentation.iris.x + iris_radii * np.cos(angles),
            segmentation.iris.y + iris_radii * np.sin(angles),
        ]
    )
    annulus_width = np.linalg.norm(iris_points_angular - pupil_points_angular, axis=1)
    minimum_width = max(MIN_ANNULUS_WIDTH_PIXELS, segmentation.pupil.radius * 0.10)
    if float(np.min(annulus_width)) < minimum_width:
        raise DatasetValidationError(
            f"iris annulus is thinner than {minimum_width:.2f} pixels"
        )

    height, width = image_shape
    all_points = np.vstack([pupil_points_angular, iris_points_angular])
    if (
        np.any(all_points[:, 0] < 0)
        or np.any(all_points[:, 0] > width - 1)
        or np.any(all_points[:, 1] < 0)
        or np.any(all_points[:, 1] > height - 1)
    ):
        raise DatasetValidationError("segmentation contour leaves the image bounds")


def _contour_radius_profile(
    contour: np.ndarray, circle: Circle, target_angles: np.ndarray
) -> np.ndarray:
    contour_points = contour.reshape(-1, 2).astype(np.float64)
    centered = contour_points - np.asarray([circle.x, circle.y])
    contour_angles = np.mod(np.arctan2(centered[:, 1], centered[:, 0]), 2 * np.pi)
    contour_radii = np.linalg.norm(centered, axis=1)
    order = np.argsort(contour_angles)
    sorted_angles = contour_angles[order]
    sorted_radii = contour_radii[order]
    unique_angles, unique_indices = np.unique(sorted_angles, return_index=True)
    unique_radii = sorted_radii[unique_indices]
    periodic_angles = np.concatenate(
        [unique_angles[-1:] - 2 * np.pi, unique_angles, unique_angles[:1] + 2 * np.pi]
    )
    periodic_radii = np.concatenate(
        [unique_radii[-1:], unique_radii, unique_radii[:1]]
    )
    return np.interp(target_angles, periodic_angles, periodic_radii).astype(np.float32)


def _validated_manifest(manifest_path: Path, feasibility: bool = False) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    missing = set(REQUIRED_MANIFEST_COLUMNS) - set(manifest.columns)
    if missing:
        raise DatasetValidationError(f"external manifest is missing columns: {sorted(missing)}")
    if manifest.empty:
        raise DatasetValidationError("external manifest cannot be empty")
    if manifest[list(REQUIRED_MANIFEST_COLUMNS)].isna().any().any():
        raise DatasetValidationError("external manifest required fields cannot be null")

    for column in (
        "dataset_name",
        "sample_id",
        "image_path",
        "person_id",
        "eye",
        "diagnosis_source",
    ):
        manifest[column] = manifest[column].astype(str).str.strip()
        if manifest[column].str.lower().isin({"", "nan", "none", "null", "<na>"}).any():
            raise DatasetValidationError(
                f"external manifest column {column!r} has missing values"
            )
    if manifest["dataset_name"].nunique() != 1:
        raise DatasetValidationError("external manifest must describe exactly one dataset_name")
    if not manifest["sample_id"].is_unique:
        raise DatasetValidationError("external manifest sample_id values must be unique")

    manifest["label"] = pd.to_numeric(manifest["label"], errors="raise")
    if not manifest["label"].isin([0, 1]).all():
        raise DatasetValidationError("external manifest labels must be 0 (control) or 1 (DM2)")
    manifest["label"] = manifest["label"].astype(np.uint8)
    inconsistent_people = manifest.groupby("person_id")["label"].nunique()
    if (inconsistent_people > 1).any():
        people = inconsistent_people[inconsistent_people > 1].index.tolist()
        raise DatasetValidationError(f"people have conflicting labels: {people}")

    manifest["eye"] = manifest["eye"].str.upper()
    allowed_eyes = ["L", "R", UNKNOWN_EYE] if feasibility else ["L", "R"]
    if not manifest["eye"].isin(allowed_eyes).all():
        raise DatasetValidationError(
            f"external manifest eye values must be {' or '.join(allowed_eyes)}"
        )
    verification_values = manifest["diagnosis_verified"].astype(str).str.strip().str.lower()
    if not verification_values.isin(["true", "false"]).all():
        raise DatasetValidationError(
            "external manifest diagnosis_verified values must be true or false"
        )
    manifest["diagnosis_verified"] = verification_values == "true"
    return manifest


def prepare_external_manifest(
    manifest_path: Path, output_dir: Path, dataset_source: str, feasibility: bool = False
) -> IrisDataset:
    """Segment and normalize a manifest cohort.

    ``feasibility=True`` prepares a cohort that cannot meet the external-validation contract
    (laterality may be ``U``); the result is marked provisional and only the feasibility mode
    of the evaluation commands accepts it.
    """
    if not dataset_source.strip():
        raise DatasetValidationError("dataset_source must identify the cohort source")
    manifest = _validated_manifest(manifest_path, feasibility=feasibility)
    dataset_name = str(manifest["dataset_name"].iloc[0])
    base_dir = manifest_path.parent

    images: list[np.ndarray] = []
    labels: list[int] = []
    dataset_names: list[str] = []
    sample_ids: list[str] = []
    person_ids: list[str] = []
    eyes: list[str] = []
    diagnosis_sources: list[str] = []
    diagnosis_verified: list[bool] = []
    source_image_paths: list[str] = []
    source_image_hashes: list[str] = []
    geometry: list[dict[str, object]] = []
    exclusions: list[dict[str, str]] = []

    for _, row in manifest.iterrows():
        image_path = Path(str(row["image_path"]))
        if not image_path.is_absolute():
            image_path = base_dir / image_path
        sample_id = str(row["sample_id"])
        try:
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise DatasetValidationError("image could not be read")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            segmentation = segment_iris(image_rgb)
            images.append(rubber_sheet_normalize(image_rgb, segmentation))
            labels.append(int(row["label"]))
            dataset_names.append(dataset_name)
            sample_ids.append(sample_id)
            person_ids.append(str(row["person_id"]))
            eyes.append(str(row["eye"]))
            diagnosis_sources.append(str(row["diagnosis_source"]))
            diagnosis_verified.append(bool(row["diagnosis_verified"]))
            source_image_paths.append(str(image_path.resolve()))
            source_image_hashes.append(sha256_file(image_path))
            geometry.append(
                {
                    "sample_id": sample_id,
                    "pupil_x": segmentation.pupil.x,
                    "pupil_y": segmentation.pupil.y,
                    "pupil_radius": segmentation.pupil.radius,
                    "iris_x": segmentation.iris.x,
                    "iris_y": segmentation.iris.y,
                    "iris_radius": segmentation.iris.radius,
                    "quality": segmentation.quality,
                }
            )
        except (DatasetValidationError, OSError, ValueError) as error:
            exclusions.append(
                {"sample_id": sample_id, "image_path": str(image_path), "reason": str(error)}
            )

    if not images:
        raise DatasetValidationError("no external image passed preprocessing")

    sample_id_array = np.asarray(sample_ids)
    person_id_array = np.asarray(person_ids)
    label_array = np.asarray(labels, dtype=np.uint8)
    hash_array = np.asarray(source_image_hashes)
    manifest_hash = sha256_file(manifest_path)
    verified_array = np.asarray(diagnosis_verified, dtype=np.bool_)
    dataset_hash = dataset_fingerprint(
        dataset_name,
        manifest_hash,
        sample_id_array,
        person_id_array,
        label_array,
        hash_array,
    )
    metadata: dict[str, object] = {
        "dataset_name": dataset_name,
        "dataset_sha256": dataset_hash,
        "dataset_source": dataset_source.strip(),
        "source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": manifest_hash,
        "dataset_role": FEASIBILITY_ROLE if feasibility else EXTERNAL_VALIDATION_ROLE,
        "sample_count": len(images),
        "excluded_count": len(exclusions),
        "person_identity_status": PROVIDED_IDENTITY_STATUS,
        "clinical_label_status": (
            VERIFIED_CLINICAL_LABEL_STATUS
            if bool(verified_array.all())
            else UNVERIFIED_CLINICAL_LABEL_STATUS
        ),
        "positive_label_name": "dm2",
        "negative_label_name": "control",
        "diagnosis_sources": sorted(set(diagnosis_sources)),
        "segmentation_method": (
            "integro-differential circles on a 640-pixel working copy: lateral-arc limbus on "
            "the minimum channel, innermost intensity-or-chroma edge for the pupil"
        ),
        "normalization": "Daugman-style rubber sheet, 201x720 RGB",
    }
    if feasibility:
        metadata["provisional_only"] = True
        metadata["unknown_eye_count"] = int(sum(eye == UNKNOWN_EYE for eye in eyes))
    dataset = IrisDataset(
        images=np.stack(images),
        labels=label_array,
        dataset_names=np.asarray(dataset_names),
        sample_ids=sample_id_array,
        person_ids=person_id_array,
        eyes=np.asarray(eyes),
        diagnosis_sources=np.asarray(diagnosis_sources),
        diagnosis_verified=verified_array,
        source_image_paths=np.asarray(source_image_paths),
        source_image_hashes=hash_array,
        metadata=metadata,
    )
    dataset.save(output_dir)
    pd.DataFrame(geometry).to_csv(output_dir / "segmentation.csv", index=False)
    (output_dir / "exclusions.json").write_text(
        json.dumps(exclusions, indent=2), encoding="utf-8"
    )
    return dataset
