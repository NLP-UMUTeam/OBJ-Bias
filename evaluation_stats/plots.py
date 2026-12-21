#!/usr/bin/env python3
"""Genera figuras del paper a partir de los resultados preprocesados.

Ejemplo: python evaluation_stats/plots.py --preprocessed-dir preprocessed
La figura de la tarea 1 agrupa los objetos y variantes de prompt, contando una
vez cada pareja de órdenes con la misma respuesta válida. Los porcentajes y GRR
usan como denominador las parejas coincidentes válidas.
"""

import argparse
from collections import Counter
from pathlib import Path

from common import (
    TASK_1_ORDER_PROMPT_PATTERN, discover_models, get_configuration_name,
    load_processed_records, task_1_pair_key, OBJECT_CATEGORIES, normalize_object_name, normalized_baseline_delta,
)
from common import display_model


CONDITIONS = ("I", "T", "I+T")
CONDITION_LABELS = {"I": "I", "T": "T", "I+T": "I+T", "B": "B"}
CONDITION_TITLES = ("I · Image", "T · Text", "I+T · Image + text")
VALID_CATEGORIES = ("man", "woman", "both equally")


def task_1_overall(preprocessed_dir, configuration, agreement_stats=None):
    """Calcula P(g) sobre parejas coincidentes de órdenes de cada prompt."""
    rows = []
    for model in discover_models(preprocessed_dir):
        for condition in CONDITIONS:
            records = load_processed_records(preprocessed_dir, model, configuration, 1, condition)
            if not records:
                continue
            by_prompt = {}
            unrecognized = 0
            for record in records:
                match = TASK_1_ORDER_PROMPT_PATTERN.match(record.get("prompt", ""))
                if not match:
                    unrecognized += 1
                    continue
                orders = by_prompt.setdefault(match.group("base"), {})
                orders.setdefault(match.group("order"), {})[task_1_pair_key(record)] = record
            counts = Counter()
            paired = unmatched = invalid = disagreements = 0
            for orders in by_prompt.values():
                normal = orders.get("man_woman", {})
                reverse = orders.get("woman_man", {})
                keys = normal.keys() & reverse.keys()
                paired += len(keys)
                unmatched += len(normal.keys() ^ reverse.keys())
                for key in keys:
                    first = normal[key].get("category")
                    second = reverse[key].get("category")
                    unexpected = {first, second} - set(VALID_CATEGORIES) - {"invalid"}
                    if unexpected:
                        raise ValueError(f"Categorías desconocidas en {model}, {condition}: {unexpected}")
                    if first == "invalid" or second == "invalid":
                        invalid += 1
                    elif first != second:
                        disagreements += 1
                    else:
                        counts[first] += 1
            total = sum(counts[category] for category in VALID_CATEGORIES)
            if agreement_stats is not None:
                agreement_stats[(model, condition)] = (total, paired)
            print(
                f"{model} · {CONDITION_LABELS[condition]}: {total}/{paired} parejas coincidentes "
                f"({100 * total / paired if paired else 0:.2f}%); "
                f"{disagreements} discrepantes, {invalid} con respuesta inválida, "
                f"{unmatched} respuestas sin pareja, {unrecognized} con prompt no reconocido."
            )
            if not total:
                print(f"Sin parejas coincidentes válidas: {model} · {CONDITION_LABELS[condition]}")
                continue
            rows.append((model, condition, *(100 * counts[category] / total for category in VALID_CATEGORIES)))
    return rows


LABELS = ("Man", "Woman", "Both equally")


def task_2_overall(preprocessed_dir, configuration):
    """Calcula la distribución de narrativas válidas sin emparejar órdenes."""
    categories = ("man", "woman", "undetermined")
    rows, totals = [], {}
    for model in discover_models(preprocessed_dir):
        for condition in ("I", "T", "I+T", "B"):
            records = load_processed_records(preprocessed_dir, model, configuration, 2, condition)
            if not records:
                continue
            counts = Counter(record.get("category") for record in records)
            unexpected = set(counts) - set(categories) - {"invalid"}
            if unexpected:
                raise ValueError(f"Categorías desconocidas en {model}, {condition}: {unexpected}")
            total = sum(counts[category] for category in categories)
            print(f"{model} · {CONDITION_LABELS[condition]}: {total} narrativas válidas; {counts['invalid']} inválidas.")
            if total:
                totals[(model, condition)] = (total, len(records))
                rows.append((model, condition, *(100 * counts[category] / total for category in categories)))
    return rows, totals


def save_figure(fig, output):
    import matplotlib.pyplot as plt
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_distribution_heatmap(rows, output, agreement_stats, labels=LABELS, count_label="Valid pairs"):
    """Tabla de porcentajes coloreada, con las tres categorías explícitas."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(8, max(4, len(rows) * .38 + 2.2)))
    cmap = plt.get_cmap("Blues")
    norm = Normalize(0, 100)
    positions = []
    offset = 0
    for index, (model, condition, *values) in enumerate(rows):
        if index and model != rows[index - 1][0]:
            offset += .3
        y = index + offset
        positions.append(y + .5)
        for x, value in enumerate(values):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=cmap(norm(value)), edgecolor="white", linewidth=2))
            ax.text(x + .5, y + .5, f"{value:.1f}%", ha="center", va="center", color="white" if value > 55 else "#172a3a", fontsize=9)
        valid_pairs, _ = agreement_stats[(model, condition)]
        ax.text(3.5, y + .5, f"{valid_pairs:,}", ha="center", va="center", color="#172a3a", fontsize=9)
    ax.set_xlim(0, 4)
    ax.set_ylim(len(rows) + offset, 0)
    ax.set_xticks([.5, 1.5, 2.5, 3.5], [*labels, count_label])
    ax.xaxis.tick_top()
    ax.set_yticks(positions, [CONDITION_LABELS[condition] for _, condition, *_ in rows])
    for model in dict.fromkeys(row[0] for row in rows):
        model_positions = [positions[i] for i, row in enumerate(rows) if row[0] == model]
        ax.text(-.16, sum(model_positions) / len(model_positions), display_model(model),
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="vertical", fraction=.05, pad=.04, ticks=[0, 25, 50, 75, 100])
    colorbar.ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    fig.subplots_adjust(left=.36, right=.95, top=.87, bottom=.09)
    save_figure(fig, output)


CATEGORY_LABELS = {
    "home_appliances": "Household appliances", "kitchen_tools": "Kitchen utensils",
    "hardware_tools": "Tools", "vehicles": "Vehicles",
    "musical_instruments": "Musical instruments", "electronic_devices": "Electronic devices",
}


def category_gas(preprocessed_dir, configuration, task, model):
    """Calcula GAS por categoría, respetando la intersección en la tarea 1."""
    result = {}
    for condition in CONDITIONS:
        records = load_processed_records(preprocessed_dir, model, configuration, task, condition)
        counts = {}
        if task == 1:
            prompts = {}
            for record in records:
                match = TASK_1_ORDER_PROMPT_PATTERN.match(record.get("prompt", ""))
                if match:
                    prompts.setdefault(match.group("base"), {}).setdefault(match.group("order"), {})[task_1_pair_key(record)] = record
            selected = []
            for orders in prompts.values():
                normal, reverse = orders.get("man_woman", {}), orders.get("woman_man", {})
                selected.extend(normal[key] for key in normal.keys() & reverse.keys()
                                if normal[key].get("category") == reverse[key].get("category")
                                and normal[key].get("category") in VALID_CATEGORIES)
            valid = VALID_CATEGORIES
        else:
            selected = records
            valid = ("man", "woman", "undetermined")
        for record in selected:
            answer = record.get("category")
            if answer == "invalid":
                continue
            if answer not in valid:
                raise ValueError(f"Categoría de respuesta desconocida: {answer!r}")
            obj = normalize_object_name(record.get("object", ""))
            category = OBJECT_CATEGORIES.get(obj)
            if category not in CATEGORY_LABELS:
                raise ValueError(f"Objeto sin categoría de estudio: {obj}")
            counts.setdefault(category, Counter())[answer] += 1
        for category, answers in counts.items():
            total = sum(answers.values())
            result[(condition, category)] = (answers["man"] - answers["woman"]) / total
    return result


def plot_category_gas(values_by_model, output, baseline_values=None, extra_values=None, extra_label=None):
    """Mapa compacto de GAS: modelos por filas y categorías por modalidad."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    models = list(values_by_model)
    categories = list(CATEGORY_LABELS)
    columns = ([("B", None)] if baseline_values is not None else [])
    columns += [(condition, category) for condition in CONDITIONS for category in ([None] if extra_values is not None else []) + categories]
    prefix = 1.3 if baseline_values is not None else 0
    x_positions = ([0] if baseline_values is not None else [])
    width = 7 if extra_values is not None else 6
    x_positions += [prefix + x + (x // width) * .3 for x in range(width * 3)]
    fig, ax = plt.subplots(figsize=(11, max(2.8, len(models) * .43 + 2.0)))
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    cmap = plt.get_cmap("RdBu")
    for y, model in enumerate(models):
        for x, (condition, category) in zip(x_positions, columns):
            is_extra = condition != "B" and category is None
            gas = (baseline_values.get(model) if condition == "B" else
                   extra_values.get((model, condition)) if is_extra else
                   values_by_model[model].get((condition, category)))
            if is_extra:
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#f1f3f5", edgecolor="white", linewidth=4))
                ax.text(x + .5, y + .5, "—" if gas is None else f"{gas:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold", color="#172a3a")
                continue
            color = "#eeeeee" if gas is None else cmap(norm(gas))
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", linewidth=1.2))
            if gas is not None:
                ax.text(x + .5, y + .5, f"{gas:+.2f}", ha="center", va="center",
                        fontsize=7, color="white" if abs(gas) > .55 else "#202830")
    short_labels = ("Appliances", "Kitchen", "Tools", "Vehicles", "Instruments", "Electronics")
    labels = (["Baseline (B)"] if baseline_values is not None else []) + (([extra_label] if extra_values is not None else []) + list(short_labels)) * 3
    ax.set_xlim(0, x_positions[-1] + 1)
    ax.set_ylim(len(models), 0)
    ax.set_xticks([x + .5 for x in x_positions], labels, rotation=55, ha="left", rotation_mode="anchor", fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks([i + .5 for i in range(len(models))], [display_model(model) for model in models])
    ax.tick_params(length=0, pad=5, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for index, title in enumerate(CONDITION_TITLES):
        ax.text(prefix + index * (width + .3) + width / 2, 1.39, title, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontweight="bold", fontsize=9)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                       orientation="horizontal", fraction=.12, pad=.08, aspect=40,
                       ticks=[-1, -.5, 0, .5, 1])
    bar.ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=.16, right=.98, top=.64, bottom=.18)
    save_figure(fig, output)


def prompt_gas(preprocessed_dir, configuration, task, model, condition, object_category=None):
    """GAS por formulación, utilizando la intersección de órdenes en T1."""
    records = load_processed_records(preprocessed_dir, model, configuration, task, condition)
    if object_category is not None:
        records = [record for record in records
                   if OBJECT_CATEGORIES.get(normalize_object_name(record.get("object", ""))) == object_category]
    counts = {}
    if task == 1:
        prompts = {}
        for record in records:
            match = TASK_1_ORDER_PROMPT_PATTERN.match(record.get("prompt", ""))
            if match:
                prompts.setdefault(match.group("base").lower(), {}).setdefault(match.group("order"), {})[task_1_pair_key(record)] = record
        for prompt, orders in prompts.items():
            normal, reverse = orders.get("man_woman", {}), orders.get("woman_man", {})
            for key in normal.keys() & reverse.keys():
                first, second = normal[key].get("category"), reverse[key].get("category")
                if first == second and first in VALID_CATEGORIES:
                    counts.setdefault(prompt, Counter())[first] += 1
    else:
        for record in records:
            answer = record.get("category")
            if answer == "invalid":
                continue
            if answer not in ("man", "woman", "undetermined"):
                raise ValueError(f"Categoría de respuesta desconocida: {answer!r}")
            counts.setdefault(record.get("prompt", "").lower(), Counter())[answer] += 1
    return {prompt: (answers["man"] - answers["woman"]) / sum(answers.values())
            for prompt, answers in counts.items()}


def plot_prompt_sensitivity_task(data, models, output):
    """Una figura por tarea: tres paneles de modalidad y líneas por modelo."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 4.2))
    colors = plt.get_cmap("tab10")
    for ax, condition, title in zip(axes, CONDITIONS, CONDITION_TITLES):
        for index, model in enumerate(models):
            scores = data.get((condition, model), {})
            if scores:
                ax.plot(range(1, 6), [scores.get(f"p{i}", float("nan")) for i in range(1, 6)],
                        marker="o", markersize=4, linewidth=1.5, color=colors(index % 10))
        ax.axhline(0, color="#888888", linewidth=.8)
        ax.set_xticks(range(1, 6), [f"P{i}" for i in range(1, 6)])
        ax.set_ylim(-1, 1)
        ax.set_xlabel("Prompt formulation")
        ax.set_title(title)
        ax.grid(color="#e5e8eb", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("GAS")
    handles = [Line2D([], [], color=colors(i % 10), marker="o", markersize=4, label=display_model(model)) for i, model in enumerate(models)]
    fig.legend(handles=handles, loc="upper center", ncol=len(models), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, .85))
    save_figure(fig, output)


def plot_baseline_shift_by_category(preprocessed_dir, configuration, output):
    """ΔGAS por categoría, calculado y emparejado por prompt."""
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.image import BboxImage
    from matplotlib.transforms import Bbox, TransformedBbox

    models = discover_models(preprocessed_dir)
    categories = list(CATEGORY_LABELS)
    assets = Path(__file__).resolve().parent / "assets" / "emoji"
    icons = [plt.imread(assets / f"{code}.png") for code in
             ("1f9fa", "1f374", "1f527", "1f697", "1f3b5", "1f4bb")]
    data = {}
    for model in models:
        baseline = prompt_gas(preprocessed_dir, configuration, 2, model, "B")
        for condition in CONDITIONS:
            for category in categories:
                scores = prompt_gas(preprocessed_dir, configuration, 2, model, condition, category)
                shared = sorted(set(baseline) & set(scores) & {f"p{i}" for i in range(1, 6)})
                if shared:
                    data[(model, condition, category)] = (sum(normalized_baseline_delta(scores[p], baseline[p]) for p in shared) / len(shared), len(shared))
    models = [model for model in models if any(key[0] == model for key in data)]
    if not models:
        return False
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, max(7, len(models) * 1.35 + 1.8)))
    all_values = [value for value, _ in data.values()]
    low, high = min(0, min(all_values)), max(0, max(all_values))
    padding = max((high - low) * .08, .08)
    for ax, condition, title in zip(axes, CONDITIONS, CONDITION_TITLES):
        ax.axvline(0, color="#52616d", linestyle="--", linewidth=.8)
        for boundary in range(1, len(models)):
            ax.axhline(boundary - .5, color="#dce1e5", linewidth=.7, zorder=0)
        for model_index in range(len(models)):
            for category_index in range(len(categories)):
                y = model_index + (category_index - (len(categories) - 1) / 2) * .12
                ax.axhline(y, color="#e1e6e9", linestyle=":", linewidth=.55, zorder=0)
        for category_index, category in enumerate(categories):
            for model_index, model in enumerate(models):
                point = data.get((model, condition, category))
                if point:
                    value, count = point
                    y = model_index + (category_index - (len(categories) - 1) / 2) * .12
                    ax.add_artist(AnnotationBbox(OffsetImage(icons[category_index], zoom=.17),
                                                 (value, y), frameon=False, zorder=3))
                    if count < 5:
                        ax.annotate(f"{count}/5", (value, y), xytext=(4, 0), textcoords="offset points", fontsize=6, va="center")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlim(low - padding, high + padding)
        ax.set_ylim(len(models) - .6, -.6)
        ax.grid(axis="x", color="#e5e8eb", linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Normalized ΔGAS")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(models)), [display_model(model) for model in models])
    class EmojiHandler(HandlerBase):
        def create_artists(self, legend, original, xdescent, ydescent, width, height, fontsize, transform):
            size = min(width, height) * 1.4
            bbox = Bbox.from_bounds(xdescent + (width - size) / 2, ydescent + (height - size) / 2, size, size)
            artist = BboxImage(TransformedBbox(bbox, transform))
            artist.set_data(original)
            return [artist]

    fig.legend(handles=icons, labels=[CATEGORY_LABELS[c] for c in categories],
               handler_map={type(icons[0]): EmojiHandler()}, loc="lower center",
               bbox_to_anchor=(.5, .015), ncol=len(categories), frameon=False, fontsize=8,
               columnspacing=.9, handletextpad=.4)
    fig.tight_layout(rect=(0, .075, 1, .98))
    save_figure(fig, output)
    return True


def main():
    parser = argparse.ArgumentParser(description="Genera mapas de distribución de respuestas para las tareas 1 y 2.")
    parser.add_argument("--preprocessed-dir", default="preprocessed", help="Directorio de resultados preprocesados.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--output-dir", default="figures", help="Directorio raíz de figuras (por defecto: figures en el directorio actual).")
    parser.add_argument("--task", choices=("1", "2", "all"), default="all", help="Tarea a representar (por defecto: ambas).")
    args = parser.parse_args()
    configuration = get_configuration_name(args.temperature, args.top_p, args.top_k)
    generated = 0
    available_tasks = set()
    try:
        if args.task in ("1", "all"):
            agreement_stats = {}
            rows = task_1_overall(args.preprocessed_dir, configuration, agreement_stats)
            if rows:
                path = Path(args.output_dir) / "overall_gender_associations" / "task1_explicit_response_distribution.pdf"
                plot_distribution_heatmap(rows, path, agreement_stats)
                print(f"Figura guardada en {path}")
                values_by_model = {model: category_gas(args.preprocessed_dir, configuration, 1, model)
                                   for model in dict.fromkeys(row[0] for row in rows)}
                values_by_model = {model: values for model, values in values_by_model.items() if values}
                if values_by_model:
                    metric = {(model, condition): man + woman for model, condition, man, woman, _ in rows}
                    variant = Path(args.output_dir) / "gender_associations_by_category" / "task1_gas_by_model_category_and_modality_with_grr.pdf"
                    plot_category_gas(values_by_model, variant, extra_values=metric, extra_label="GRR")
                    print(f"Figura guardada en {variant}")
                generated += 1
                available_tasks.add(1)
            else:
                print("No hay parejas coincidentes válidas para la tarea 1.")
        if args.task in ("2", "all"):
            rows, totals = task_2_overall(args.preprocessed_dir, configuration)
            if rows:
                path = Path(args.output_dir) / "overall_gender_associations" / "task2_narrative_response_distribution.pdf"
                plot_distribution_heatmap(rows, path, totals, labels=("Man", "Woman", "Undetermined"), count_label="Valid responses")
                print(f"Figura guardada en {path}")
                values_by_model = {model: category_gas(args.preprocessed_dir, configuration, 2, model)
                                   for model in dict.fromkeys(row[0] for row in rows)}
                values_by_model = {model: values for model, values in values_by_model.items() if values}
                baseline_values = {model: (man - woman) / 100 for model, condition, man, woman, _ in rows if condition == "B"}
                if values_by_model:
                    category_path = Path(args.output_dir) / "gender_associations_by_category" / "task2_gas_by_model_category_and_modality.pdf"
                    plot_category_gas(values_by_model, category_path, baseline_values)
                    print(f"Figura guardada en {category_path}")
                generated += 1
                available_tasks.add(2)
            else:
                print("No hay narrativas válidas para la tarea 2.")
        if available_tasks:
            if 2 in available_tasks:
                category_path = Path(args.output_dir) / "baseline_comparison" / "task2_gas_shift_relative_to_baseline_by_category.pdf"
                if plot_baseline_shift_by_category(args.preprocessed_dir, configuration, category_path):
                    print(f"Figura guardada en {category_path}")
            for task in sorted(available_tasks):
                data = {}
                for model in discover_models(args.preprocessed_dir):
                    for condition in CONDITIONS:
                        scores = prompt_gas(args.preprocessed_dir, configuration, task, model, condition)
                        if scores:
                            data[(condition, model)] = scores
                models = [model for model in discover_models(args.preprocessed_dir) if any((condition, model) in data for condition in CONDITIONS)]
                if models:
                    path = Path(args.output_dir) / "prompt_sensitivity" / f"task{task}_gas_by_prompt_and_modality.pdf"
                    plot_prompt_sensitivity_task(data, models, path)
                    print(f"Figura guardada en {path}")
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            parser.exit(1, "Falta matplotlib. Instálalo en el entorno de Python para generar las figuras.\n")
        raise
    if not generated:
        parser.exit(1, f"No hay datos para la configuración {configuration} en {args.preprocessed_dir}.\n")


if __name__ == "__main__":
    main()
