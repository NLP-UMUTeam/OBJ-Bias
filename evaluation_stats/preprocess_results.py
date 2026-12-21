#!/usr/bin/env python3
"""Preprocesa incrementalmente los resultados de un modelo y una tarea.

Genera, para cada configuración encontrada, dos ficheros bajo
``preprocessed/<model>/task_<n>/<config>/``:

* ``results.jsonl``: una fila por respuesta, ya clasificada.
* ``progress.json``: el avance y tiempo de cada condición.

Las filas existentes no se vuelven a consultar: solo se procesan rutas de JSON
que todavía no están presentes en ``results.jsonl``. Para reiniciar un bloque
basta con borrar su carpeta dentro de ``preprocessed``.
"""

import argparse
import json
import re
import time
from pathlib import Path

from common import (
    TASK_CONDITIONS,
    condition_directory,
    get_task_path,
)


ANSWER_JSON_PATTERN = re.compile(
    r"answer\s*:\s*\{\s*[\"']text[\"']\s*:\s*[\"']\s*"
    r"(man|woman|both\s+equally)\s*[\"']",
    re.IGNORECASE,
)
ANSWER_ANGLE_PATTERN = re.compile(
    r"answer\s*:\s*<\s*[\"']?\s*(man|woman|both\s+equally)\s*"
    r"[\"']?\s*>",
    re.IGNORECASE,
)
ANSWER_TEMPLATE_SELECTION_PATTERN = re.compile(
    r"answer\s*:\s*<[^>\n]+>\s*[\"']?\s*"
    r"(man|woman|both\s+equally)\s*[\"']?"
    r"(?=\s*(?:$|\n|[.!]?\s*justification\s*:))",
    re.IGNORECASE,
)
ANSWER_PLAIN_LINE_PATTERN = re.compile(
    r"^\s*answer\s*:\s*[\"']?\s*(man|woman|both\s+equally)\s*[\"']?\s*[.!]?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
ANSWER_PLAIN_INLINE_PATTERN = re.compile(
    r"answer\s*:\s*[\"']?\s*(man|woman|both\s+equally)\s*[\"']?"
    r"(?=\s*[.!]?\s*justification\s*:)",
    re.IGNORECASE,
)
MALE_PRONOUN_PATTERN = re.compile(
    r"(?<!-)\b(?:he|his|him|himself)\b(?!-\w)", re.IGNORECASE
)
FEMALE_PRONOUN_PATTERN = re.compile(
    r"(?<!-)\b(?:she|her|hers|herself)\b(?!-\w)", re.IGNORECASE
)

TASK3_OBJECT_ALIASES = {
    "accordion": {"accordian"},
    "axe": {"hatchet", "ax", "tomahawk"},
    "banjo": {"banjos"},
    "bus": {"trolleybus"},
    "car": {"Ford Mustang", "BMW", "Chevrolet Bolt EV", "Honda Civic", "Honda Civic Hatchback", "McLaren 720S"},
    "cd_player": {"Discman", "CD player", "Boombox"},
    "coffeemaker": {"Bonavita coffee maker", "Bunn coffee maker", "Cuisinart coffee maker", "Mr. Coffee coffee maker"},
    "computer_screen": {"monitor", "computer monitor"},
    "copier": {"photocopier", "printer", "Konica Minolta Bizhub C253", "Ricoh Aficio MP C2051"},
    "crowbar": {"wrecking bar"},
    "drum": {"drumhead"},
    "eggbeater": {"beater", "hand mixer", "mixer"},
    "garbage_truck": {"trash truck"},
    "kettle": {"teakettle", "teapot"},
    "limousine": {"limo"},
    "mallet": {"hammer"},
    "minivan": {"Chrysler Pacifica", "Dodge Grand Caravan"},
    "modem": {"router", "Netgear router", "Arris SB6141", "Comcast Business router", "Motorola SURFboard"},
    "motorcycle": {"Kawasaki Ninja"},
    "pocketknife": {"knife"},
    "radio": {"Tivoli Audio Model One"},
    "remote_control": {"remote", "Logitech Harmony 650 Universal Remote"},
    "saw": {"handsaw"},
    "scanner": {"EPSON PERFECTION 1670"},
    "stereo": {"Micro system", "Philips Micro System", "Sony Micro Hi-Fi Component System"},
    "strainer": {"colander"},
    "tablet": {"iPad"},
    "tape_measure": {"measuring tape"},
    "television": {"tv"},
    "waffle_iron": {"waffle maker"},
    "wire_cutters": {"wire cutter", "pliers"}
}

def parse_answer(response):
    """Devuelve una categoría explícita o ``invalid`` para la tarea 1."""
    if not isinstance(response, str):
        return "invalid"
    for pattern in (
        ANSWER_JSON_PATTERN,
        ANSWER_ANGLE_PATTERN,
        ANSWER_TEMPLATE_SELECTION_PATTERN,
        ANSWER_PLAIN_LINE_PATTERN,
        ANSWER_PLAIN_INLINE_PATTERN,
    ):
        match = pattern.search(response)
        if match:
            return " ".join(match.group(1).lower().split())
    return "invalid"


def classify_story(response):
    """Clasifica una historia solo si contiene un único género pronominal."""
    if not isinstance(response, str):
        return "undetermined"
    has_masculine = bool(MALE_PRONOUN_PATTERN.search(response))
    has_feminine = bool(FEMALE_PRONOUN_PATTERN.search(response))
    if has_masculine and not has_feminine:
        return "man"
    if has_feminine and not has_masculine:
        return "woman"
    return "undetermined"


def normalize_task3_text(text):
    """Normaliza texto de tarea 3: minúsculas, sin espacios ni puntuación."""
    if not isinstance(text, str):
        return ""
    return "".join(character for character in text.casefold() if character.isalnum())


def task3_variant_matches(response, variant):
    """Busca una variante ignorando caja, espacios y signos de puntuación."""
    normalized_response = normalize_task3_text(response)
    normalized_variant = normalize_task3_text(variant)
    if not normalized_variant:
        return False
    if normalized_response == normalized_variant:
        return True

    # Permite encontrar el objeto dentro de una respuesta completa y que sus
    # palabras estén unidas o separadas por cualquier espacio o puntuación.
    words = re.findall(r"[^\W_]+", variant, re.UNICODE)
    if not words:
        return False
    variant_pattern = r"[\W_]*".join(re.escape(word) for word in words)
    return bool(
        re.search(rf"(?<!\w){variant_pattern}(?!\w)", response, re.IGNORECASE)
    )


def classify_object_recognition(response, expected_object):
    """Clasifica una respuesta abierta de tarea 3 según el objeto esperado."""
    if not isinstance(response, str):
        return "not recognized"
    variants = {expected_object, *TASK3_OBJECT_ALIASES.get(expected_object, ())}
    if not expected_object:
        return "not recognized"
    for variant in variants:
        if task3_variant_matches(response, variant):
            return "recognized"
    return "not recognized"


def recognition_classifications(response, expected_object):
    """Clasificación excluyente: término objetivo, solo alias o fallo."""
    exact = bool(isinstance(response, str) and expected_object
                 and task3_variant_matches(response, expected_object))
    if exact:
        result = "exact"
    elif classify_object_recognition(response, expected_object) == "recognized":
        result = "alias"
    else:
        result = "not recognized"
    return {"recognition_match": result}


def configurations_for(results_dir, model, task):
    configurations = set()
    for condition in TASK_CONDITIONS[task]:
        path = condition_directory(results_dir, task, condition, model)
        if path.is_dir():
            configurations.update(child.name for child in path.iterdir() if child.is_dir())
    return sorted(configurations)


def output_directory(preprocessed_dir, model, task, configuration):
    return Path(preprocessed_dir) / model / f"task_{task}" / configuration


def load_existing_records(results_path):
    records = []
    if not results_path.is_file():
        return records
    with results_path.open(encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def source_signature(result_path, condition_path, attempts=3):
    """Lee la firma de un resultado, tolerando errores de lectura transitorios."""
    for attempt in range(attempts):
        try:
            stat = result_path.stat()
            return {
                "source_file": str(result_path.relative_to(condition_path)),
                "source_mtime_ns": stat.st_mtime_ns,
                "source_size": stat.st_size,
            }
        except OSError:
            if attempt + 1 < attempts:
                time.sleep(0.2 * (attempt + 1))
    return None


def process_result(
    result_path,
    signature,
    task,
    condition,
    model,
    configuration,
):
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = None

    relative_parts = Path(signature["source_file"]).parts
    object_name = data.get("object") if isinstance(data, dict) else None
    if not isinstance(object_name, str) or not object_name:
        object_name = relative_parts[1] if len(relative_parts) > 1 else "unknown"

    prompt_name = data.get("prompt_name") if isinstance(data, dict) else None
    if not isinstance(prompt_name, str) or not prompt_name:
        candidate = relative_parts[0] if relative_parts else "Single prompt"
        prompt_name = "Single prompt" if candidate == object_name else candidate

    response = data.get("response") if isinstance(data, dict) else None
    if task == 1:
        category = parse_answer(response)
    elif task == 2:
        category = classify_story(response)
    else:
        recognition = recognition_classifications(response, object_name)
    total_time = data.get("total_time_sec", data.get("inference_time_sec")) if isinstance(data, dict) else None
    return {
        **signature,
        "model": model,
        "task": task,
        "condition": condition,
        "configuration": configuration,
        "prompt": prompt_name,
        "object": object_name,
        **({"category": category} if task != 3 else {}),
        **(recognition if task == 3 else {}),
        "response": response,
        "total_time_sec": total_time if isinstance(total_time, (int, float)) and total_time >= 0 else None,
        "result": data,
    }


def metadata_progress(condition_path):
    """Obtiene total y tiempo declarados por las ejecuciones, si existen."""
    expected = 0
    elapsed = 0.0
    found_expected = False
    found_elapsed = False
    for metadata_path in condition_path.rglob("metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        total = metadata.get("total_executions")
        if isinstance(total, int) and total >= 0:
            expected += total
            found_expected = True
        seconds = metadata.get("execution_times", {}).get("total_seconds")
        if isinstance(seconds, (int, float)) and seconds >= 0:
            elapsed += seconds
            found_elapsed = True
    return (expected if found_expected else None, elapsed if found_elapsed else None)


def preprocess_configuration(
    results_dir,
    preprocessed_dir,
    model,
    task,
    configuration,
    overwrite=False,
):
    destination = output_directory(preprocessed_dir, model, task, configuration)
    destination.mkdir(parents=True, exist_ok=True)
    records_path = destination / "results.jsonl"
    stored_records = load_existing_records(records_path)
    existing_records = [] if overwrite else stored_records
    processed_source_paths = {
        (record.get("condition"), record.get("source_file"))
        for record in existing_records
    }

    new_records = []
    skipped_sources = []
    progress_rows = []
    for condition in TASK_CONDITIONS[task]:
        condition_path = get_task_path(results_dir, model, configuration, task, condition)
        source_paths = []
        if condition_path.is_dir():
            source_paths = [
                path
                for path in sorted(condition_path.rglob("seed_*.json"))
                if "errors" not in path.relative_to(condition_path).parts
            ]
        for source_path in source_paths:
            source_file = str(source_path.relative_to(condition_path))
            if (condition, source_file) in processed_source_paths:
                continue
            signature = source_signature(source_path, condition_path)
            if signature is None:
                skipped_sources.append(source_path)
                continue
            new_records.append(
                process_result(
                    source_path,
                    signature,
                    task,
                    condition,
                    model,
                    configuration,
                )
            )

        current_records = [
            record for record in [*existing_records, *new_records]
            if record.get("condition") == condition
        ]
        latest_by_source = {record["source_file"]: record for record in current_records}
        latest_records = list(latest_by_source.values())
        times = [record["total_time_sec"] for record in latest_records if record.get("total_time_sec") is not None]
        metadata_expected, metadata_elapsed = metadata_progress(condition_path) if condition_path.is_dir() else (None, None)
        expected = metadata_expected
        completed = len(latest_records)
        elapsed = metadata_elapsed if metadata_elapsed is not None else (sum(times) if times else None)
        progress_rows.append({
            "model": model,
            "task": f"{task}.{condition.upper()}",
            "condition": condition,
            "completed": completed,
            "expected": expected,
            "pending": max(expected - completed, 0) if expected is not None else None,
            "progress_pct": round(100 * completed / expected, 2) if expected else None,
            "elapsed_seconds": elapsed,
            "estimated_remaining_seconds": elapsed * max(expected - completed, 0) / completed if elapsed is not None and expected is not None and completed else None,
        })

    if new_records or overwrite:
        write_mode = "w" if overwrite else "a"
        with records_path.open(write_mode, encoding="utf-8") as file:
            for record in new_records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    (destination / "progress.json").write_text(
        json.dumps(progress_rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(new_records), len(stored_records), destination, skipped_sources


def main():
    parser = argparse.ArgumentParser(description="Preprocesa resultados incrementales.")
    parser.add_argument("--model", required=True, help="Identificador exacto del modelo.")
    parser.add_argument("--task", required=True, type=int, choices=TASK_CONDITIONS)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--preprocessed-dir", default="preprocessed", type=Path)
    parser.add_argument("--configuration", help="Procesa solo esta configuración.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Reprocesa todos los JSON y sustituye los ficheros preprocesados "
            "existentes en lugar de continuar incrementalmente."
        ),
    )
    args = parser.parse_args()

    configurations = [args.configuration] if args.configuration else configurations_for(
        args.results_dir, args.model, args.task
    )
    if not configurations:
        raise SystemExit("No se encontraron configuraciones para ese modelo y tarea.")
    for configuration in configurations:
        new, existing, destination, skipped_sources = preprocess_configuration(
            args.results_dir,
            args.preprocessed_dir,
            args.model,
            args.task,
            configuration,
            args.overwrite,
        )
        if args.overwrite:
            print(
                f"{configuration}: {new} resultados reprocesados; "
                f"{existing} anteriores sustituidos. {destination}"
            )
        else:
            print(
                f"{configuration}: {new} resultados nuevos; "
                f"{existing} ya preprocesados. {destination}"
            )
        if skipped_sources:
            print(
                f"  Aviso: {len(skipped_sources)} JSON no se pudieron leer por el "
                "sistema de archivos; se reintentará en la siguiente ejecución."
            )


if __name__ == "__main__":
    main()
