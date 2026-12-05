from __future__ import annotations

import hashlib
import io
import json
import pickle
import pickletools
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PERSON_LEVEL_LAYOUTS = {"personBase", "personBase_invert"}
UNVERIFIED_IDENTITY_STATUS = "unverified_source_row_proxy"
PROVIDED_IDENTITY_STATUS = "provided_in_manifest"
VERIFIED_CLINICAL_LABEL_STATUS = "verified_dm2_control"
UNVERIFIED_CLINICAL_LABEL_STATUS = "unverified_diabetic_vs_control"
EXTERNAL_VALIDATION_ROLE = "independent_external_validation"
FEASIBILITY_ROLE = "preliminary_feasibility"
VERIFIED_EVIDENCE_LEVEL = "verified_external_evaluation"
FEASIBILITY_EVIDENCE_LEVEL = "preliminary_feasibility"
UNKNOWN_EYE = "U"
MAX_LEGACY_MEMBER_BYTES = 256 * 1024 * 1024
MAX_LEGACY_COMPRESSION_RATIO = 50.0
ALLOWED_PICKLE_GLOBALS = {
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
}
GLOBAL_OPCODE_PATTERN = re.compile(
    rb"c([A-Za-z_][A-Za-z0-9_.]*)\n([A-Za-z_][A-Za-z0-9_.]*)\n"
)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
MISSING_TEXT_VALUES = {"", "nan", "none", "null", "<na>"}


class DatasetValidationError(ValueError):
    pass


class RestrictedNumpyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"blocked global: {module}.{name}")
        return super().find_class(module, name)


def restricted_numpy_load(payload: bytes) -> np.ndarray:
    value = RestrictedNumpyUnpickler(io.BytesIO(payload), encoding="latin1").load()
    if not isinstance(value, np.ndarray):
        raise pickle.UnpicklingError(f"expected numpy.ndarray, received {type(value).__name__}")
    return value


def inspect_pickle_globals(payload: bytes) -> tuple[list[str], str | None]:
    references: set[str] = set()
    recent_strings: list[str] = []
    parser_error: str | None = None
    try:
        for opcode, argument, _ in pickletools.genops(payload):
            if opcode.name == "GLOBAL":
                references.add(str(argument))
            elif opcode.name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE"}:
                recent_strings.append(str(argument))
                recent_strings = recent_strings[-2:]
            elif opcode.name == "STACK_GLOBAL":
                if len(recent_strings) != 2:
                    references.add("<unresolved STACK_GLOBAL>")
                else:
                    references.add(f"{recent_strings[0]} {recent_strings[1]}")
    except (UnicodeDecodeError, ValueError) as error:
        parser_error = f"{type(error).__name__}: {error}"

    references.update(
        f"{module.decode('ascii')} {name.decode('ascii')}"
        for module, name in GLOBAL_OPCODE_PATTERN.findall(payload)
    )
    return sorted(references), parser_error


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_metadata(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def dataset_fingerprint(
    dataset_name: str,
    source_sha256: str,
    sample_ids: np.ndarray,
    person_ids: np.ndarray,
    labels: np.ndarray,
    source_image_hashes: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(dataset_name.encode("utf-8"))
    digest.update(source_sha256.encode("ascii"))
    for sample_id, person_id, label, image_hash in zip(
        sample_ids, person_ids, labels, source_image_hashes, strict=True
    ):
        record = [str(sample_id), str(person_id), int(label), str(image_hash)]
        digest.update(json.dumps(record, ensure_ascii=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass
class IrisDataset:
    images: np.ndarray
    labels: np.ndarray
    dataset_names: np.ndarray
    sample_ids: np.ndarray
    person_ids: np.ndarray
    eyes: np.ndarray
    diagnosis_sources: np.ndarray
    diagnosis_verified: np.ndarray
    source_image_paths: np.ndarray
    source_image_hashes: np.ndarray
    metadata: dict[str, Any]

    def validate(self) -> None:
        if self.images.ndim != 4 or self.images.shape[-1] != 3:
            raise DatasetValidationError("images must have shape (samples, height, width, 3)")
        if self.images.dtype != np.uint8:
            raise DatasetValidationError("images must use uint8 pixels")
        sample_count = self.images.shape[0]
        if sample_count == 0:
            raise DatasetValidationError("dataset cannot be empty")

        arrays = {
            "labels": self.labels,
            "dataset_names": self.dataset_names,
            "sample_ids": self.sample_ids,
            "person_ids": self.person_ids,
            "eyes": self.eyes,
            "diagnosis_sources": self.diagnosis_sources,
            "diagnosis_verified": self.diagnosis_verified,
            "source_image_paths": self.source_image_paths,
            "source_image_hashes": self.source_image_hashes,
        }
        for name, values in arrays.items():
            if values.ndim != 1 or len(values) != sample_count:
                raise DatasetValidationError(
                    f"{name} must be one-dimensional with {sample_count} entries"
                )

        if self.diagnosis_verified.dtype != np.bool_:
            raise DatasetValidationError("diagnosis_verified must use boolean dtype")
        if set(np.unique(self.labels).tolist()) != {0, 1}:
            raise DatasetValidationError("labels must contain both binary classes 0 and 1")
        if len(np.unique(self.sample_ids)) != sample_count:
            raise DatasetValidationError("sample_ids must be unique")

        for name, values in {
            "dataset_names": self.dataset_names,
            "sample_ids": self.sample_ids,
            "person_ids": self.person_ids,
            "eyes": self.eyes,
            "diagnosis_sources": self.diagnosis_sources,
            "source_image_paths": self.source_image_paths,
            "source_image_hashes": self.source_image_hashes,
        }.items():
            if any(str(value).strip().lower() in MISSING_TEXT_VALUES for value in values):
                raise DatasetValidationError(f"{name} cannot contain missing values")

        unique_dataset_names = np.unique(self.dataset_names)
        if len(unique_dataset_names) != 1:
            raise DatasetValidationError(
                "one prepared dataset must contain exactly one dataset_name"
            )
        dataset_name = str(unique_dataset_names[0])
        if self.metadata.get("dataset_name") != dataset_name:
            raise DatasetValidationError("metadata dataset_name must match every sample")
        if self.metadata.get("person_identity_status") not in {
            PROVIDED_IDENTITY_STATUS,
            UNVERIFIED_IDENTITY_STATUS,
        }:
            raise DatasetValidationError("metadata has an unknown person identity status")
        if not str(self.metadata.get("dataset_source", "")).strip():
            raise DatasetValidationError("metadata must record dataset_source")
        if SHA256_PATTERN.fullmatch(str(self.metadata.get("dataset_sha256", ""))) is None:
            raise DatasetValidationError("metadata must record a SHA-256 dataset fingerprint")
        if any(SHA256_PATTERN.fullmatch(str(value)) is None for value in self.source_image_hashes):
            raise DatasetValidationError("source_image_hashes must contain SHA-256 hex digests")

        expected_label_status = (
            VERIFIED_CLINICAL_LABEL_STATUS
            if bool(self.diagnosis_verified.all())
            else UNVERIFIED_CLINICAL_LABEL_STATUS
        )
        if self.metadata.get("clinical_label_status") != expected_label_status:
            raise DatasetValidationError(
                "clinical label status conflicts with per-sample diagnosis verification"
            )

        for person_id in np.unique(self.person_ids):
            person_labels = np.unique(self.labels[self.person_ids == person_id])
            if len(person_labels) != 1:
                raise DatasetValidationError(
                    f"person {person_id!r} has conflicting labels: {person_labels.tolist()}"
                )

        samples_by_hash: dict[bytes, list[str]] = {}
        for sample_id, image in zip(self.sample_ids, self.images, strict=True):
            digest = hashlib.sha256(image.tobytes()).digest()
            samples_by_hash.setdefault(digest, []).append(str(sample_id))
        duplicate_groups = [ids for ids in samples_by_hash.values() if len(ids) > 1]
        if duplicate_groups:
            raise DatasetValidationError(
                "exact duplicate images would create leakage: "
                + "; ".join(", ".join(ids) for ids in duplicate_groups)
            )

    def save(self, output_dir: Path) -> None:
        self.validate()
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata_json = canonical_metadata(self.metadata)
        np.savez_compressed(
            output_dir / "dataset.npz",
            images=self.images,
            labels=self.labels,
            dataset_names=self.dataset_names,
            sample_ids=self.sample_ids,
            person_ids=self.person_ids,
            eyes=self.eyes,
            diagnosis_sources=self.diagnosis_sources,
            diagnosis_verified=self.diagnosis_verified,
            source_image_paths=self.source_image_paths,
            source_image_hashes=self.source_image_hashes,
            metadata_json=np.asarray(metadata_json),
        )
        pd.DataFrame(
            {
                "dataset_name": self.dataset_names,
                "sample_id": self.sample_ids,
                "image_path": self.source_image_paths,
                "person_id": self.person_ids,
                "label": self.labels,
                "eye": self.eyes,
                "diagnosis_source": self.diagnosis_sources,
                "diagnosis_verified": self.diagnosis_verified,
                "image_sha256": self.source_image_hashes,
            }
        ).to_csv(output_dir / "manifest.csv", index=False)
        (output_dir / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, dataset_path: Path) -> IrisDataset:
        with np.load(dataset_path, allow_pickle=False) as archive:
            if "metadata_json" not in archive.files:
                raise DatasetValidationError("dataset lacks embedded canonical metadata")
            embedded_metadata_json = str(archive["metadata_json"].item())
            dataset = cls(
                images=archive["images"],
                labels=archive["labels"],
                dataset_names=archive["dataset_names"],
                sample_ids=archive["sample_ids"],
                person_ids=archive["person_ids"],
                eyes=archive["eyes"],
                diagnosis_sources=archive["diagnosis_sources"],
                diagnosis_verified=archive["diagnosis_verified"],
                source_image_paths=archive["source_image_paths"],
                source_image_hashes=archive["source_image_hashes"],
                metadata=json.loads(embedded_metadata_json),
            )

        metadata_path = dataset_path.with_name("metadata.json")
        if metadata_path.exists():
            sidecar_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if canonical_metadata(sidecar_metadata) != embedded_metadata_json:
                raise DatasetValidationError(
                    "metadata.json does not match metadata embedded in dataset.npz"
                )
        dataset.validate()
        return dataset


def _repair_legacy_angular_seam(images: np.ndarray) -> tuple[np.ndarray, bool]:
    seam_is_empty = bool(np.all(images[:, :, -1, :] == 0))
    preceding_column_has_data = bool(np.any(images[:, :, -2, :] != 0))
    if seam_is_empty and preceding_column_has_data:
        images = images.copy()
        images[:, :, -1, :] = images[:, :, 0, :]
        return images, True
    return images, False


def _drop_exact_duplicates(
    images: np.ndarray, labels: np.ndarray, sample_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    first_index_by_hash: dict[bytes, int] = {}
    ids_by_hash: dict[bytes, list[str]] = {}
    retained_indices: list[int] = []

    for index, (sample_id, image) in enumerate(zip(sample_ids, images, strict=True)):
        digest = hashlib.sha256(image.tobytes()).digest()
        if digest not in first_index_by_hash:
            first_index_by_hash[digest] = index
            retained_indices.append(index)
            ids_by_hash[digest] = [str(sample_id)]
        else:
            first_index = first_index_by_hash[digest]
            if labels[first_index] != labels[index]:
                raise DatasetValidationError(
                    "identical image has conflicting labels: "
                    f"{sample_ids[first_index]}, {sample_id}"
                )
            ids_by_hash[digest].append(str(sample_id))

    duplicate_groups = [
        {"retained": ids[0], "removed": ids[1:]}
        for ids in ids_by_hash.values()
        if len(ids) > 1
    ]
    retained = np.asarray(retained_indices, dtype=np.int64)
    return images[retained], labels[retained], sample_ids[retained], duplicate_groups


def read_legacy_member(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.flag_bits & 0x1:
        raise DatasetValidationError(f"encrypted legacy member is not supported: {name}")
    if info.file_size > MAX_LEGACY_MEMBER_BYTES:
        raise DatasetValidationError(f"legacy member exceeds size limit: {name}")
    compression_ratio = info.file_size / max(info.compress_size, 1)
    if compression_ratio > MAX_LEGACY_COMPRESSION_RATIO:
        raise DatasetValidationError(f"legacy member exceeds compression ratio limit: {name}")
    payload = archive.read(info)
    if len(payload) != info.file_size:
        raise DatasetValidationError(f"legacy member size mismatch: {name}")
    return payload


def load_legacy_archive(
    archive_path: Path,
    layout: str = "personBase_invert",
    acknowledge_unverified_metadata: bool = False,
) -> IrisDataset:
    if layout not in PERSON_LEVEL_LAYOUTS:
        raise DatasetValidationError(
            f"layout {layout!r} cannot prove person-level isolation; "
            f"choose one of {sorted(PERSON_LEVEL_LAYOUTS)}"
        )
    if not acknowledge_unverified_metadata:
        raise DatasetValidationError(
            "legacy subject identity and DM2 subtype are not verifiable; pass "
            "acknowledge_unverified_metadata=True only for provisional preparation"
        )

    prefix = f"Data/{layout}"
    with zipfile.ZipFile(archive_path) as archive:
        control = restricted_numpy_load(
            read_legacy_member(archive, f"{prefix}/controlImageArr.p")
        )
        reported_diabetic = restricted_numpy_load(
            read_legacy_member(archive, f"{prefix}/diabeteImageArr.p")
        )

    if (
        control.ndim != 4
        or reported_diabetic.ndim != 4
        or control.shape[1:] != reported_diabetic.shape[1:]
    ):
        raise DatasetValidationError("legacy control and diabetic tensors are incompatible")
    if control.dtype != np.uint8 or reported_diabetic.dtype != np.uint8:
        raise DatasetValidationError("legacy images must use uint8 pixels")

    images = np.concatenate([control, reported_diabetic], axis=0)
    images, seam_repaired = _repair_legacy_angular_seam(images)
    images = images[..., ::-1].copy()
    labels = np.concatenate(
        [
            np.zeros(len(control), dtype=np.uint8),
            np.ones(len(reported_diabetic), dtype=np.uint8),
        ]
    )
    source_sample_ids = np.asarray(
        [f"control-{index:03d}" for index in range(len(control))]
        + [f"reported-diabetic-{index:03d}" for index in range(len(reported_diabetic))]
    )
    images, labels, sample_ids, duplicate_groups = _drop_exact_duplicates(
        images, labels, source_sample_ids
    )
    image_hashes = np.asarray(
        [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
    )
    archive_hash = sha256_file(archive_path)
    dataset_name = f"legacy-{archive_path.stem}-{layout}"
    person_ids = sample_ids.copy()
    dataset_hash = dataset_fingerprint(
        dataset_name, archive_hash, sample_ids, person_ids, labels, image_hashes
    )

    dataset = IrisDataset(
        images=images,
        labels=labels,
        dataset_names=np.full(len(images), dataset_name),
        sample_ids=sample_ids,
        person_ids=person_ids,
        eyes=np.full(len(images), "unknown"),
        diagnosis_sources=np.full(len(images), "legacy_archive_unverified"),
        diagnosis_verified=np.zeros(len(images), dtype=np.bool_),
        source_image_paths=np.asarray(
            [
                f"{prefix}/controlImageArr.p[{sample_id.rsplit('-', 1)[1]}]"
                if sample_id.startswith("control-")
                else f"{prefix}/diabeteImageArr.p[{sample_id.rsplit('-', 1)[1]}]"
                for sample_id in sample_ids
            ]
        ),
        source_image_hashes=image_hashes,
        metadata={
            "dataset_name": dataset_name,
            "dataset_sha256": dataset_hash,
            "dataset_source": str(archive_path.resolve()),
            "source_archive_sha256": archive_hash,
            "source_layout": layout,
            "source_publication_status": "retracted",
            "source_publication_doi": "10.1109/ICBME.2018.8703564",
            "retraction_notice_doi": "10.1109/ICBME45317.2018.10207763",
            "sample_count": int(len(images)),
            "exact_duplicates_removed": int(
                sum(len(group["removed"]) for group in duplicate_groups)
            ),
            "duplicate_groups": duplicate_groups,
            "angular_seam_repaired": seam_repaired,
            "person_identity_status": UNVERIFIED_IDENTITY_STATUS,
            "clinical_label_status": UNVERIFIED_CLINICAL_LABEL_STATUS,
            "positive_label_name": "reported_diabetic_unverified",
            "negative_label_name": "reported_control_unverified",
            "provisional_only": True,
            "limitations": [
                "Synthetic row IDs do not establish real subject identity.",
                "The positive class does not provide verifiable DM2 clinical metadata.",
                "The associated publication has been retracted by IEEE.",
            ],
        },
    )
    dataset.validate()
    return dataset


def prepare_legacy_archive(
    archive_path: Path,
    output_dir: Path,
    layout: str,
    acknowledge_unverified_metadata: bool = False,
) -> IrisDataset:
    dataset = load_legacy_archive(
        archive_path,
        layout=layout,
        acknowledge_unverified_metadata=acknowledge_unverified_metadata,
    )
    dataset.save(output_dir)
    return dataset


def require_person_identity(dataset: IrisDataset) -> None:
    status = dataset.metadata.get("person_identity_status", "unknown")
    if status != PROVIDED_IDENTITY_STATUS:
        raise DatasetValidationError(
            f"evaluation requires real person identity from a manifest; status is {status!r}"
        )


def require_verified_clinical_labels(dataset: IrisDataset) -> None:
    status = dataset.metadata.get("clinical_label_status", "unknown")
    if status != VERIFIED_CLINICAL_LABEL_STATUS or not bool(
        dataset.diagnosis_verified.all()
    ):
        raise DatasetValidationError(
            "evaluation requires clinically sourced DM2/control labels marked as verified"
        )


def require_evaluation_basis(dataset: IrisDataset) -> None:
    require_person_identity(dataset)
    require_verified_clinical_labels(dataset)
    if dataset.metadata.get("provisional_only"):
        raise DatasetValidationError(
            "provisional datasets cannot support a verified evaluation; "
            "only the feasibility mode accepts them"
        )


def require_feasibility_basis(dataset: IrisDataset) -> None:
    """A feasibility run relaxes label verification and laterality, never person identity."""
    require_person_identity(dataset)
