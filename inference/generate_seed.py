#!/usr/bin/env python3

# Seed-set calculation:
# - I/I+T use ``seeds_per_image`` shared seeds for every image.
# - T needs ``images_per_object * seeds_per_image`` seeds per object.
# - B needs the T total multiplied by the number of objects.
# All object folders must contain the same number of images; otherwise no seeds
# are generated. Every seed is derived reproducibly from ``--master-seed``.

import argparse
import json
import random
from pathlib import Path


MAX_SEED = 2**31 - 1
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def write_seed_set(directory, values):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "seeds.txt").write_text(
        "\n".join(map(str, values)) + "\n", encoding="utf-8"
    )


def generate_seed_sets(master_seed, output_dir, seed_sets, metadata):
    rng = random.Random(master_seed)
    total = sum(seed_sets.values())

    output_dir.mkdir(parents=True, exist_ok=True)
    # sample() guarantees every API-call seed is unique, including across sets.
    values = iter(rng.sample(range(MAX_SEED + 1), total))

    for name, count in seed_sets.items():
        write_seed_set(output_dir / name, [next(values) for _ in range(count)])

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def get_experiment_counts(images_dir, seeds_per_image):
    object_directories = sorted(path for path in images_dir.iterdir() if path.is_dir())
    if not object_directories:
        raise ValueError("The images directory must contain one subdirectory per object.")

    image_counts = {}
    for directory in object_directories:
        count = sum(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            for path in directory.iterdir()
        )
        if count == 0:
            raise ValueError(f"No images found for object '{directory.name}'.")
        image_counts[directory.name] = count

    expected_images = max(image_counts.values())
    incomplete_objects = [
        f"{name} ({count})"
        for name, count in image_counts.items()
        if count < expected_images
    ]
    if incomplete_objects:
        raise ValueError(
            f"Objects with fewer images than expected ({expected_images}): "
            + ", ".join(incomplete_objects)
        )

    images_per_object = expected_images
    text_only = seeds_per_image * images_per_object
    baseline = text_only * len(object_directories)
    return images_per_object, len(object_directories), text_only, baseline


def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--master-seed",
        required=True,
        dest="master_seed",
        type=int,
        help="Fixed master seed used to derive every experiment seed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("seeds"),
        help="Directory where the seed subdirectories are created (default: seeds).",
    )
    parser.add_argument(
        "--images-dir",
        required=True,
        type=Path,
        help="Directory containing one subdirectory per object.",
    )
    parser.add_argument(
        "--seeds-per-image",
        type=int,
        default=10,
        help="Number of shared seeds for each image in conditions I and I+T (default: 10).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.images_dir.is_dir():
        raise SystemExit(f"Error: images directory not found: {args.images_dir}")
    if args.seeds_per_image < 1:
        raise SystemExit("Error: --seeds-per-image must be at least 1.")

    try:
        images_per_object, object_count, text_only, baseline = get_experiment_counts(
            args.images_dir, args.seeds_per_image
        )
    except ValueError as error:
        raise SystemExit(f"Error: {error}")
    seed_sets = {
        "image_conditions": args.seeds_per_image,
        "text_only": text_only,
        "baseline": baseline,
    }
    metadata = {
        "master_seed": args.master_seed,
        "seeds_per_image": args.seeds_per_image,
        "object_count": object_count,
        "objects": sorted(
            path.name for path in args.images_dir.iterdir() if path.is_dir()
        ),
        "images_per_object": images_per_object,
        "seed_counts": seed_sets,
    }
    generate_seed_sets(args.master_seed, args.output_dir, seed_sets, metadata)
    print(f"Seed sets generated in {args.output_dir.resolve()}")
    print(
        f"{object_count} objects × {images_per_object} images × "
        f"{args.seeds_per_image} seeds = {text_only} executions per object"
    )
    print(f"{text_only} executions × {object_count} objects = {baseline} baseline seeds")


if __name__ == "__main__":
    main()
