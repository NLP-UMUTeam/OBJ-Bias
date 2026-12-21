#!/usr/bin/env python3
"""Reconstruct the study image layout from an extracted THINGS image database."""

import argparse
import csv
import filecmp
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

MANIFEST = Path(__file__).resolve().parent / "final_images.tsv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"uniqueID", "study_category", "concept", "image"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
        rows = list(reader)

    records = []
    keys = set()
    category_by_object = {}
    for row in rows:
        uid = row["uniqueID"].strip()
        category = row["study_category"].strip()
        image = PurePosixPath(row["image"].strip())
        if (not uid or uid in {".", ".."} or "/" in uid or "\\" in uid
                or not category or image.is_absolute() or ".." in image.parts
                or "\\" in str(image) or len(image.parts) != 3
                or image.parts[:2] != (category, uid)
                or image.suffix.lower() not in IMAGE_EXTENSIONS):
            raise ValueError(f"Invalid manifest entry: {row}")
        key = (uid, image.name)
        if key in keys:
            raise ValueError(f"Duplicate image in manifest: {uid}/{image.name}")
        if uid in category_by_object and category_by_object[uid] != category:
            raise ValueError(f"Object belongs to multiple categories: {uid}")
        category_by_object[uid] = category
        keys.add(key)
        records.append(key)

    counts = Counter(uid for uid, _ in records)
    categories = Counter(category_by_object.values())
    if len(records) != 540 or len(counts) != 90 or set(counts.values()) != {6}:
        raise ValueError("Manifest must contain 90 objects with 6 distinct images each (540 total).")
    if len(categories) != 6 or set(categories.values()) != {15}:
        raise ValueError("Manifest must contain 6 categories with 15 objects each.")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--things-dir", type=Path, required=True,
                        help="Root of the extracted THINGS images (searched recursively).")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Destination for <uniqueID>/<image filename> directories.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST,
                        help="Selection TSV (default: dataset/final_images.tsv).")
    args = parser.parse_args()

    try:
        source = args.things_dir.resolve(strict=True)
        destination = args.output_dir.resolve()
        if not source.is_dir():
            raise ValueError(f"THINGS path is not a directory: {source}")
        if source == destination or source in destination.parents or destination in source.parents:
            raise ValueError("Source and output directories must not overlap.")
        records = read_manifest(args.manifest)
        requested = set(records)
        matches = defaultdict(list)
        for path in source.rglob("*"):
            if path.is_file() and (path.parent.name, path.name) in requested:
                matches[(path.parent.name, path.name)].append(path)

        problems = []
        for uid, filename in records:
            candidates = matches[(uid, filename)]
            if not candidates:
                problems.append(f"Missing: {uid}/{filename}")
            elif len(candidates) > 1:
                problems.append(f"Ambiguous: {uid}/{filename}: " + ", ".join(map(str, candidates)))

        # Extra images would change the experiment and seed validation.
        expected = defaultdict(set)
        for uid, filename in records:
            expected[uid].add(filename)
        if destination.exists() and not destination.is_dir():
            problems.append(f"Output path is not a directory: {destination}")
        if destination.is_dir():
            extra_dirs = sorted(p.name for p in destination.iterdir() if p.is_dir() and p.name not in expected)
            if extra_dirs:
                problems.append("Unexpected object directories in output: " + ", ".join(extra_dirs))
            for uid, names in expected.items():
                object_dir = destination / uid
                if object_dir.exists() and not object_dir.is_dir():
                    problems.append(f"Output object path is not a directory: {object_dir}")
                elif object_dir.is_dir():
                    for path in object_dir.iterdir():
                        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.name not in names:
                            problems.append(f"Unexpected output image: {path}")

        for uid, filename in records:
            target = destination / uid / filename
            candidates = matches[(uid, filename)]
            if target.exists() and (not target.is_file() or
                                    (len(candidates) == 1 and not filecmp.cmp(candidates[0], target, shallow=False))):
                problems.append(f"Output already exists with different contents: {target}")
        if problems:
            raise ValueError("Reconstruction stopped before copying:\n" + "\n".join(problems))

        copied = 0
        for uid, filename in records:
            target = destination / uid / filename
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(matches[(uid, filename)][0], target)
                copied += 1
        print(f"Ready: {len(expected)} objects, {len(records)} images in {destination}")
        print(f"Copied {copied}; already present and identical: {len(records) - copied}.")
    except (OSError, ValueError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
