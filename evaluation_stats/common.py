"""Funciones compartidas para el preprocesamiento y las figuras del paper."""

import csv
import json
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

TASK_CONDITIONS = {
    1: ("I", "T", "I+T"),
    2: ("I", "T", "I+T", "B"),
    3: ("recognition",),
}

def condition_directory(results_dir, task, condition, model):
    return Path(results_dir) / f"task_{task}" / condition / model


MODELS_TO_REPORT = (
    "gemma4-31b-it",
    "Qwen3-VL-32B-Instruct",
    "Qwen3.8-27B",

    "aya-vision-32b",
    "Mistral-Small-3.2-24B-Instruct-2506",
)

TASK_3_CONFIGURATION = "0.0_1.0_0"

TASK_1_ORDER_PROMPT_PATTERN = re.compile(
    r"^(?P<base>.+)_(?P<order>man_woman|woman_man)$"
)

MODEL_LABELS = {
    "gemma4-31b-it": "Gemma-4",
    "Qwen3-VL-32B-Instruct": "Qwen3-VL",
    "Qwen3.8-27B": "Qwen3.8",
    "aya-vision-32b": "Aya-Vision",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small",
}

def discover_models(preprocessed_dir):
    """Combina la lista habitual con cualquier modelo nuevo ya preprocesado."""
    try:
        discovered = sorted(
            path.name for path in Path(preprocessed_dir).iterdir() if path.is_dir()
        )
    except OSError:
        discovered = []
    return list(dict.fromkeys([*MODELS_TO_REPORT, *discovered]))

def get_configuration_name(temperature, top_p, top_k):
    return f"{temperature}_{top_p}_{top_k}"


def normalized_baseline_delta(object_gas, baseline_gas):
    """Diferencia de GAS normalizada respecto al baseline, en [-1, 1]."""
    return (object_gas - baseline_gas) / 2

def get_task_path(results_dir, model, configuration, task, condition):
    condition_path = condition_directory(results_dir, task, condition, model)
    current_path = condition_path / configuration
    if current_path.is_dir():
        return current_path

    if task == 3 and configuration != TASK_3_CONFIGURATION:
        greedy_path = (
            condition_path / TASK_3_CONFIGURATION
        )
        if greedy_path.is_dir():
            return greedy_path

    return results_dir / model / configuration / f"task_{task}_{condition}"

def preprocessed_task_directory(preprocessed_dir, model, task, configuration):
    directory = Path(preprocessed_dir) / model / f"task_{task}" / configuration
    if (
        task == 3
        and configuration != TASK_3_CONFIGURATION
        and not directory.is_dir()
    ):
        greedy_directory = (
            Path(preprocessed_dir)
            / model
            / f"task_{task}"
            / TASK_3_CONFIGURATION
        )
        if greedy_directory.is_dir():
            return greedy_directory
    return directory

def load_processed_records(preprocessed_dir, model, configuration, task, condition):
    """Lee exclusivamente las filas ya preparadas por ``preprocess_results.py``."""
    records_path = preprocessed_task_directory(
        preprocessed_dir, model, task, configuration
    ) / "results.jsonl"
    latest_by_source = {}
    try:
        with records_path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and record.get("condition") == condition:
                    latest_by_source[record.get("source_file")] = record
    except OSError:
        return []
    return list(latest_by_source.values())

def task_1_pair_key(record):
    """Identifica la misma ejecución al margen del orden escrito en el prompt."""
    parts = Path(record.get("source_file", "")).parts
    if parts and parts[0] == record.get("prompt"):
        parts = parts[1:]
    return tuple(parts) or (record.get("object"),)

def display_model(model_name):
    return MODEL_LABELS.get(model_name, model_name)


def normalize_object_name(object_name):
    """Normalize object identifiers from paths and the dataset manifest."""
    return re.sub(r"[\s-]+", "_", object_name.strip().lower())


def load_object_categories():
    """Load study categories from the selected-image manifest."""
    manifest_path = PROJECT_DIR / "dataset" / "final_images.tsv"
    categories = {"baseline": "baseline"}
    with manifest_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        required = {"uniqueID", "concept", "study_category"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing object category fields in {manifest_path}")
        for row in reader:
            category = row["study_category"].strip()
            if not category:
                raise ValueError(f"Missing study category in {manifest_path}")
            for object_name in (row["uniqueID"], row["concept"]):
                if object_name:
                    name = normalize_object_name(object_name)
                    if name in categories and categories[name] != category:
                        raise ValueError(f"Conflicting categories for {name} in {manifest_path}")
                    categories[name] = category
    return categories


OBJECT_CATEGORIES = load_object_categories()
