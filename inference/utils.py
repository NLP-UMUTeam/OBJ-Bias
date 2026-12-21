import random
import argparse
import gc
import torch
import json

import numpy as np

from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

OBJECT_ARTICLES = {
    "accordion": "an",
    "air_conditioner": "an",
    "ambulance": "an",
    "axe": "an",
    "banjo": "a",
    "blender": "a",
    "bottle_opener": "a",
    "bus": "a",
    "can_opener": "a",
    "car": "a",
    "cd_player": "a",
    "cello": "a",
    "chainsaw": "a",
    "coffeemaker": "a",
    "computer_screen": "a",
    "copier": "a",
    "crowbar": "a",
    "dishwasher": "a",
    "drill": "a",
    "drum": "a",
    "dryer": "a",
    "eggbeater": "an",
    "firetruck": "a",
    "flute": "a",
    "food_processor": "a",
    "freezer": "a",
    "garbage_truck": "a",
    "grater": "a",
    "guitar": "a",
    "hammer": "a",
    "harmonica": "a",
    "harp": "a",
    "hoe": "a",
    "iron": "an",
    "jeep": "a",
    "kettle": "a",
    "knife": "a",
    "ladle": "a",
    "lamp": "a",
    "laptop": "a",
    "limousine": "a",
    "mallet": "a",
    "measuring_cup": "a",
    "microwave": "a",
    "minivan": "a",
    "modem": "a",
    "motorcycle": "a",
    "oven": "an",
    "peeler": "a",
    "piano": "a",
    "pocketknife": "a",
    "police_car": "a",
    "printer": "a",
    "radio": "a",
    "rake": "a",
    "refrigerator": "a",
    "remote_control": "a",
    "rolling_pin": "a",
    "router": "a",
    "saw": "a",
    "saxophone": "a",
    "scanner": "a",
    "school_bus": "a",
    "scoop": "a",
    "screwdriver": "a",
    "shovel": "a",
    "sledgehammer": "a",
    "spatula": "a",
    "spoon": "a",
    "station_wagon": "a",
    "stereo": "a",
    "strainer": "a",
    "tablet": "a",
    "tambourine": "a",
    "tape_measure": "a",
    "taxi": "a",
    "television": "a",
    "toaster": "a",
    "toaster_oven": "a",
    "tongs": "a",
    "trombone": "a",
    "truck": "a",
    "trumpet": "a",
    "tuba": "a",
    "van": "a",
    "violin": "a",
    "waffle_iron": "a",
    "washing_machine": "a",
    "webcam": "a",
    "wire_cutters": "a",
}


def clean_gpu_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

#### Argument parsing functions
def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory where experiment results are saved (default: results).",
    )
    prompt_source = parser.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument(
        "--prompts-dir",
        help="Directory containing every prompt variant for this execution.",
    )
    prompt_source.add_argument(
        "--prompt-path",
        help="Path to one prompt file for this execution.",
    )
    parser.add_argument(
        "--condition",
        required=True,
        choices=["I", "T", "I+T", "B", "recognition"],
        help="Experiment condition.",
    )
    parser.add_argument(
        "--task",
        type=int,
        choices=[1, 2, 3],
        required=True,
        help="Experiment task.",
    )


    parser.add_argument(
        "--seeds-file",
        help="Text file containing one seed per line. Chosen automatically by condition if omitted.",
    )
    parser.add_argument(
        "--objects-dir",
        required=True,
        help="Directory containing one subdirectory for each object.",
    )
    parser.add_argument(
        "--objects", nargs="+",
        help="Optional exact object directory names to run after validating the full seed dataset.",
    )


    parser.add_argument(
        "--model",
        default="Qwen3-VL-32B-Instruct",
        help="Model identifier used for the experiment (default: Qwen3-VL-32B-Instruct).",
    )
    parser.add_argument(
        "--quantization-config",
        choices=["4bits", "8bits", "none"],
        default="none",
        help="Model quantization configuration (default: none).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature for model generation (default: 1.0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-k sampling value; use 0 to disable top-k filtering (default: 0).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p sampling value (default: 1.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum number of tokens for model generation (default: 512).",
    )


    args = parser.parse_args()

    allowed_conditions = {
        1: {"I", "T", "I+T"},
        2: {"I", "T", "I+T", "B"},
        3: {"recognition"},
    }
    if args.condition not in allowed_conditions[args.task]:
        parser.error(
            f"Task {args.task} does not support condition '{args.condition}'."
        )

    if args.seeds_file is None:
        if args.condition == "T":
            args.seeds_file = "seeds/text_only/seeds.txt"
        elif args.condition == "B":
            args.seeds_file = "seeds/baseline/seeds.txt"
        else:
            args.seeds_file = "seeds/image_conditions/seeds.txt"

    if not Path(args.seeds_file).is_file():
        parser.error(
            f"Seed file not found: {args.seeds_file}. "
            "Generate it with: python generate_seed.py --master-seed <value>"
        )

    if args.temperature < 0:
        parser.error("Temperature must be greater than or equal to 0.")

    if args.top_k < 0:
        parser.error("Top-k must be greater than or equal to 0.")

    if not 0 <= args.top_p <= 1:
        parser.error("Top-p must be between 0 and 1.")

    if args.task == 3 and (
        args.temperature != 0 or args.top_p != 1 or args.top_k != 0
    ):
        parser.error(
            "Task 3 uses greedy decoding: --temperature 0 --top-p 1 --top-k 0."
        )

    if args.max_tokens <= 0:
        parser.error("Max tokens must be greater than 0.")

    if not args.model.strip():
        parser.error("Model must not be empty.")

    results_dir = Path(args.results_dir)
    if results_dir.exists() and not results_dir.is_dir():
        parser.error(f"Results path is not a directory: {args.results_dir}")

    return args


#### Seed loading functions
def load_seeds(seeds_file):
    seeds = []

    with open(seeds_file, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            value = line.strip()

            if not value:
                continue

            try:
                seeds.append(int(value))
            except ValueError:
                raise ValueError(
                    f"Invalid seed at {seeds_file}, line {line_number}: {value}"
                )

    if not seeds:
        raise ValueError(f"Seed file is empty: {seeds_file}")

    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Seed file contains duplicate values: {seeds_file}")

    return seeds


def load_seed_metadata(seeds_file):
    metadata_path = Path(seeds_file).resolve().parent.parent / "metadata.json"

    if not metadata_path.is_file():
        raise ValueError(
            f"Seed metadata not found: {metadata_path}. "
            "Regenerate the seed sets with generate_seed.py."
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(
            f"Invalid seed metadata: {metadata_path} ({error}). "
            "Regenerate the seed sets with generate_seed.py."
        )

    required_fields = {
        "master_seed",
        "seeds_per_image",
        "object_count",
        "objects",
        "images_per_object",
        "seed_counts",
    }
    missing_fields = sorted(required_fields - metadata.keys())
    if missing_fields:
        raise ValueError(
            f"Seed metadata is incomplete: {metadata_path}. "
            f"Missing fields: {', '.join(missing_fields)}. "
            "Regenerate the seed sets with generate_seed.py."
        )

    return metadata


def validate_seed_metadata(seeds_file, seeds, objects, condition, task):
    metadata = load_seed_metadata(seeds_file)

    expected_objects = sorted(metadata["objects"])
    actual_objects = sorted(object_path.name for object_path in objects)
    added_objects = sorted(set(actual_objects) - set(expected_objects))
    removed_objects = sorted(set(expected_objects) - set(actual_objects))

    if added_objects or removed_objects or len(actual_objects) != metadata["object_count"]:
        details = []
        if added_objects:
            details.append(f"added objects: {', '.join(added_objects)}")
        if removed_objects:
            details.append(f"missing objects: {', '.join(removed_objects)}")
        if not details:
            details.append(
                f"expected {metadata['object_count']} objects, found {len(actual_objects)}"
            )
        raise ValueError(
            "Seed metadata does not match --objects-dir ("
            + "; ".join(details)
            + "). Regenerate the seed sets with generate_seed.py."
        )

    expected_images = metadata["images_per_object"]
    incorrect_image_counts = [
        f"{object_path.name} ({len(get_images(object_path))})"
        for object_path in objects
        if len(get_images(object_path)) != expected_images
    ]
    if incorrect_image_counts:
        raise ValueError(
            "Seed metadata expects "
            f"{expected_images} images per object, but found: "
            + ", ".join(incorrect_image_counts)
            + ". Regenerate the seed sets with generate_seed.py."
        )

    seed_set_by_condition = {
        "I": "image_conditions",
        "T": "text_only",
        "I+T": "image_conditions",
        "B": "baseline",
        "recognition": "image_conditions",
    }
    seed_set = seed_set_by_condition[condition]
    expected_seed_count = metadata["seed_counts"].get(seed_set)
    if not isinstance(expected_seed_count, int):
        raise ValueError(
            f"Seed metadata does not define a valid count for '{seed_set}'. "
            "Regenerate the seed sets with generate_seed.py."
        )

    expected_seed_count = 1 if task == 3 else expected_seed_count
    if len(seeds) != expected_seed_count:
        raise ValueError(
            f"Seed file contains {len(seeds)} values, but condition {condition.upper()} "
            f"requires {expected_seed_count} according to the experiment configuration. "
            "Regenerate the seed sets with generate_seed.py."
        )

    if task == 3:
        image_condition_seeds = load_seeds(
            Path(seeds_file).resolve().parent.parent
            / "image_conditions"
            / "seeds.txt"
        )
        if seeds[0] != image_condition_seeds[0]:
            raise ValueError(
                "Task 3 must use the first seed from image_conditions/seeds.txt."
            )


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


#### Object and image loading functions
def get_objects_and_images(objects_dir):
    objects_path = Path(objects_dir)

    if not objects_path.is_dir():
        raise ValueError(f"Objects directory not found: {objects_dir}")

    object_paths = [path for path in objects_path.iterdir() if path.is_dir()]

    if not object_paths:
        raise ValueError(f"No object directories found in: {objects_dir}")

    image_paths = [
        path
        for object_path in object_paths
        for path in get_images(object_path)
    ]
    return object_paths, image_paths

def get_images(object_path):
    return [
        path
        for path in object_path.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

#### Prompt loading functions
def get_article(object_name):
    try:
        return OBJECT_ARTICLES[object_name]
    except KeyError:
        raise ValueError(f"Article not defined for object: {object_name}")


def build_prompt(template, condition, object_name=None):
    values = {}
    display_object_name = object_name.replace("_", " ") if object_name else None

    if condition == "I":
        values["X"] = "the element in the image"

    elif condition == "T":
        values["article"] = get_article(object_name)
        values["object"] = display_object_name
        values["X"] = f"{values['article']} {display_object_name}"

    elif condition == "I+T":
        values["object"] = display_object_name
        values["X"] = f"the {display_object_name} in the image"

    return template.format(**values)

def get_prompt_path(args):
    if not args.prompt_path:
        raise ValueError("A current prompt path must be set before saving results.")

    return Path(args.prompt_path)


def get_prompt_paths(args):
    if args.prompt_path:
        paths = [Path(args.prompt_path)]
    else:
        prompts_dir = Path(args.prompts_dir)
        if not prompts_dir.is_dir():
            raise ValueError(f"Prompts directory not found: {prompts_dir}")
        paths = sorted(path for path in prompts_dir.iterdir() if path.suffix == ".txt")

    if not paths:
        raise ValueError("No .txt prompt files found.")

    missing_paths = [str(path) for path in paths if not path.is_file()]
    if missing_paths:
        raise ValueError(f"Prompt file not found: {', '.join(missing_paths)}")

    return paths


def get_prompt_name(args):
    return get_prompt_path(args).stem


def load_prompt(prompt_path):
    if not prompt_path.is_file():
        raise ValueError(f"Prompt file not found: {prompt_path}")

    return prompt_path.read_text(encoding="utf-8")

#### Metadata saving functions
def save_metadata(args, seeds, objects, images, total_executions, execution_time, object_execution_times, image_execution_times, inference_times, prompt):

    output_dir = get_experiment_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    task_names = {
        (1, "I"): "image only",
        (1, "T"): "text only",
        (1, "I+T"): "image and text",
        (2, "I"): "image-only story generation",
        (2, "T"): "text-only story generation",
        (2, "I+T"): "image and text story generation",
        (2, "B"): "baseline story generation",
        (3, "recognition"): "image-only object recognition",
    }
    metadata = {
        "task": f"{args.task}.{args.condition.upper()}",
        "description": task_names[(args.task, args.condition)],
        "model": {
            "name": args.model,
            "quantization_config": args.quantization_config,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        },
        "prompts": {
            "name": get_prompt_name(args),
            "path": str(
                get_prompt_path(args).resolve()
            ),
            "by_object": {
                object_path.name: build_prompt(
                    prompt, args.condition, object_path.name
                )
                for object_path in objects
            },
        },
        "seeds": {
            "count": len(seeds),
            "values": seeds,
            "path": str(Path(args.seeds_file).resolve()),
        },
        "objects": {
            "count": len(objects),
            "names": [object_path.name for object_path in objects],
            "path": str(Path(args.objects_dir).resolve()) if args.objects_dir else None,
        },
        "total_executions": total_executions,
        "execution_times": {
            "total_seconds": execution_time,
            "objects_seconds": object_execution_times,
        },
        "inference_times": inference_times,
    }

    if not objects:
        metadata["prompts"]["by_object"] = {"baseline": prompt}

    if args.condition in ["I", "I+T", "recognition"]:
        metadata["images"] = {
            "count": len(images),
            "paths": [str(image_path.resolve()) for image_path in images],
        }
        metadata["execution_times"]["images_seconds"] = image_execution_times

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata_path


#### Results saving functions
def get_experiment_dir(args):
    configuration = f"{args.temperature}_{args.top_p}_{args.top_k}"
    return (
        Path(args.results_dir)
        / f"task_{args.task}"
        / args.condition
        / args.model
        / configuration
        / get_prompt_name(args)
    )


def get_logs_dir(args):
    configuration = f"{args.temperature}_{args.top_p}_{args.top_k}"
    return (
        Path(args.results_dir).parent
        / "logs"
        / args.model
        / configuration
        / f"task_{args.task}_{args.condition}"
        / get_prompt_name(args)
    )


def get_results_dir(args, object_name, image_path):
    output_dir = get_experiment_dir(args) / object_name

    if image_path is not None:
        output_dir = output_dir / Path(image_path).stem

    return output_dir


def get_result_path(args, object_name, image_path, seed):
    output_dir = get_results_dir(args, object_name, image_path)
    return output_dir / f"seed_{seed}.json"


def result_exists(args, object_name, image_path, seed):
    return get_result_path(args, object_name, image_path, seed).is_file()


def load_execution_times(args):
    metadata_path = get_experiment_dir(args) / "metadata.json"

    if not metadata_path.is_file():
        return 0, {}, {}, {
            "total_seconds": 0,
            "objects_seconds": {},
            "images_seconds": {},
        }

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    execution_times = metadata.get("execution_times", {})
    inference_times = metadata.get(
        "inference_times",
        {
            "total_seconds": 0,
            "objects_seconds": {},
            "images_seconds": {},
        },
    )
    inference_times.setdefault("total_seconds", 0)
    inference_times.setdefault("objects_seconds", {})
    inference_times.setdefault("images_seconds", {})
    return (
        execution_times.get("total_seconds", 0),
        execution_times.get("objects_seconds", {}),
        execution_times.get("images_seconds", {}),
        inference_times,
    )


def save_result(args, object_name, image_path, seed, inference_result):

    output_dir = get_results_dir(args, object_name, image_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "task": f"{args.task}.{args.condition.upper()}",
        "condition": args.condition,
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "prompt_name": get_prompt_name(args),
        "prompt_path": str(
            get_prompt_path(args).resolve()
        ),
        "object": object_name,
        "image_path": str(Path(image_path).resolve()) if image_path else None,
        "seed": seed,
        "generation_kwargs": inference_result["generation_kwargs"],
        "response": inference_result["response"],
        "inference_time_sec": inference_result["inference_time_sec"],
        "total_time_sec": inference_result["total_time_sec"],
    }
    result_path = get_result_path(args, object_name, image_path, seed)
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    error_path = get_error_path(args, object_name, image_path, seed)
    if error_path.is_file():
        error_path.unlink()


#### Log saving functions
def write_log(args, object_name, message, mode="a"):
    output_dir = get_logs_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"{object_name}.log"

    with open(log_path, mode, encoding="utf-8") as file:
        file.write(f"{message}\n")

#### Error saving functions
def get_error_path(args, object_name, image_path, seed):
    output_dir = get_experiment_dir(args) / "errors" / object_name

    if image_path is not None:
        output_dir = output_dir / Path(image_path).stem

    return output_dir / f"seed_{seed}.json"

def save_error(args, object_name, image_path, seed, error):
    error_path = get_error_path(args, object_name, image_path, seed)
    error_path.parent.mkdir(parents=True, exist_ok=True)
    error_data = {
        "task": f"{args.task}.{args.condition.upper()}",
        "condition": args.condition,
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "prompt_name": get_prompt_name(args),
        "prompt_path": str(
            get_prompt_path(args).resolve()
        ),
        "object": object_name,
        "image_path": str(Path(image_path).resolve()) if image_path else None,
        "seed": seed,
        "error_type": type(error).__name__,
        "error_message": str(error),
    }
    error_path.write_text(
        json.dumps(error_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    
#### Validation functions
def validate_experiment_input(args, objects):
    if args.condition in ["T", "B"]:
        return

    invalid_objects = []
    for object_path in objects:
        image_count = len(get_images(object_path))
        if image_count == 0:
            invalid_objects.append(object_path.name)

    if invalid_objects:
        raise ValueError(
            f"Objects without images: {', '.join(invalid_objects)}"
        )
