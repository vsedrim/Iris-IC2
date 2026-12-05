"""Build the feasibility manifest for the Farabi base (Iridology_dataset) from its own files.

Layout of the base: <photos-root>/<Group>/<Group>/<person>/<photo>.JPG, with Group in
{Control, Diabetes} and one folder per person. A "-1" suffix is a second folder of the same
ID. The "ans" subfolders hold images processed by the authors and are not used. The two
spreadsheets give, per person: ID, Age, Gender, Eye (L, R or B for both) and, for the diabetic
group, DiabeteType, ControllingManner and DRtype.

Why this cohort is feasibility-only, and how the manifest says so:
- person_id comes from the folder, so every photo of a person stays in one fold;
- eye is L or R only when the spreadsheet names a single eye. For B the photos do not say
  which eye is which, so the manifest records U;
- labels come from the authors' spreadsheet and were not verified by this project
  (diagnosis_verified=false). The criterion used for the controls is not documented;
- people whose DiabeteType is not 2 are left out, and listed.

The manifest holds local paths and person identifiers: keep it outside the repository.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

SHEET_NAMESPACE = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
GROUPS = {"Control": ("control", 0), "Diabetes": ("diabetes", 1)}
DIAGNOSIS_SOURCE = "authors_spreadsheet_farabi_hospital"


def _column_index(reference: str) -> int:
    index = 0
    for letter in re.match(r"[A-Z]+", reference).group(0):
        index = index * 26 + (ord(letter) - 64)
    return index - 1


def read_people(sheet_path: Path) -> dict[int, dict[str, str]]:
    """First worksheet of an .xlsx as {ID: row}; summary rows without a numeric ID are skipped."""
    with zipfile.ZipFile(sheet_path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", SHEET_NAMESPACE):
                shared.append("".join(node.text or "" for node in item.iter() if node.text))
        root = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows: list[list[str]] = []
    for row in root.iter(f"{{{SHEET_NAMESPACE['m']}}}row"):
        cells: dict[int, str] = {}
        for cell in row.findall("m:c", SHEET_NAMESPACE):
            value = cell.find("m:v", SHEET_NAMESPACE)
            text = "" if value is None else (value.text or "")
            if cell.get("t") == "s" and text:
                text = shared[int(text)]
            cells[_column_index(cell.get("r"))] = text.strip()
        if cells:
            rows.append([cells.get(index, "") for index in range(max(cells) + 1)])
    header = rows[0]
    people: dict[int, dict[str, str]] = {}
    for row in rows[1:]:
        record = dict(zip(header, row + [""] * (len(header) - len(row)), strict=False))
        if record.get("ID", "").isdigit():
            people[int(record["ID"])] = record
    return people


def build_manifest(
    photos_root: Path, control_sheet: Path, diabetic_sheet: Path, dataset_name: str
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    sheets = {"Control": read_people(control_sheet), "Diabetes": read_people(diabetic_sheet)}
    rows: list[dict[str, object]] = []
    left_out: list[dict[str, str]] = []
    for group, (prefix, label) in GROUPS.items():
        group_root = photos_root / group / group
        if not group_root.exists():
            group_root = photos_root / group
        for person_dir in sorted(path for path in group_root.iterdir() if path.is_dir()):
            person_number = int(person_dir.name.split("-")[0])
            person_id = f"{prefix}-{person_number:03d}"
            record = sheets[group].get(person_number, {})
            if label == 1 and record.get("DiabeteType") != "2":
                left_out.append(
                    {
                        "person_id": person_id,
                        "reason": f"DiabeteType is {record.get('DiabeteType', 'missing')!r}, not 2",
                    }
                )
                continue
            eye = record.get("Eye", "").upper()
            for photo in sorted(person_dir.glob("*.JPG")):
                rows.append(
                    {
                        "dataset_name": dataset_name,
                        "sample_id": f"{person_id}-{person_dir.name}-{photo.stem}",
                        "image_path": str(photo.resolve()),
                        "person_id": person_id,
                        "label": label,
                        "eye": eye if eye in {"L", "R"} else "U",
                        "diagnosis_source": DIAGNOSIS_SOURCE,
                        "diagnosis_verified": False,
                    }
                )
    return pd.DataFrame(rows), left_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos-root", type=Path, required=True)
    parser.add_argument("--control-sheet", type=Path, required=True)
    parser.add_argument("--diabetic-sheet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Manifest CSV to write")
    parser.add_argument("--dataset-name", default="farabi-iridology-dataset")
    args = parser.parse_args()

    manifest, left_out = build_manifest(
        args.photos_root, args.control_sheet, args.diabetic_sheet, args.dataset_name
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)
    people = manifest.drop_duplicates("person_id")
    summary = {
        "photos": int(len(manifest)),
        "photos_by_label": {str(k): int(v) for k, v in manifest["label"].value_counts().items()},
        "people": int(len(people)),
        "people_by_label": {str(k): int(v) for k, v in people["label"].value_counts().items()},
        "photos_by_eye": {str(k): int(v) for k, v in manifest["eye"].value_counts().items()},
        "people_left_out": left_out,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
