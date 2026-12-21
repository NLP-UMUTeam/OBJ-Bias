#!/usr/bin/env python3
"""Genera una tabla LaTeX de las distribuciones de las tareas 1 y 2.

Tarea 1: distribución, GAS y GRR sobre parejas con respuesta válida coincidente.
Tarea 2: distribución, GAS y GRR sobre narrativas válidas. En ambas tareas,
Invalid es la proporción de respuestas individuales inválidas sobre el total
registrado para ese modelo y condición, antes de aplicar la intersección.
"""

import argparse
import random
import statistics
from collections import Counter
from pathlib import Path

from common import (display_model, discover_models, get_configuration_name, load_processed_records,
                    normalize_object_name, task_1_pair_key, TASK_1_ORDER_PROMPT_PATTERN, OBJECT_CATEGORIES,
                    TASK_3_CONFIGURATION, normalized_baseline_delta)
from plots import task_1_overall, task_2_overall, category_gas, CATEGORY_LABELS

CONDITION_LABELS = {"I": "I", "T": "T", "I+T": "I+T", "B": "B"}


def latex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def invalid_percentage(preprocessed_dir, model, configuration, task, condition):
    records = load_processed_records(preprocessed_dir, model, configuration, task, condition)
    return 100 * sum(record.get("category") == "invalid" for record in records) / len(records)


def bootstrap_gender_metrics(preprocessed_dir, configuration, task, model, condition, samples, rng):
    """IC percentil agrupado por objeto, conservando la regla de cada tarea."""
    records = load_processed_records(preprocessed_dir, model, configuration, task, condition)
    if task == 1:
        prompts = {}
        for record in records:
            match = TASK_1_ORDER_PROMPT_PATTERN.match(record.get("prompt", ""))
            if match:
                prompts.setdefault(match.group("base"), {}).setdefault(match.group("order"), {})[task_1_pair_key(record)] = record
        selected = []
        for orders in prompts.values():
            normal, reverse = orders.get("man_woman", {}), orders.get("woman_man", {})
            selected.extend(normal[key] for key in sorted(normal.keys() & reverse.keys())
                            if normal[key].get("category") == reverse[key].get("category")
                            and normal[key].get("category") in ("man", "woman", "both equally"))
        valid = ("man", "woman", "both equally")
    else:
        selected = records
        valid = ("man", "woman", "undetermined")
    groups = {}
    for record in selected:
        if record.get("category") not in valid:
            continue
        obj = normalize_object_name(record.get("object", ""))
        if not obj or obj in ("unknown", "baseline"):
            continue
        groups.setdefault(obj, Counter())[record["category"]] += 1
    if len(groups) < 2:
        return None
    clusters = [groups[obj] for obj in sorted(groups)]
    gas, grr = [], []
    for _ in range(samples):
        counts = sum((rng.choice(clusters) for _ in clusters), Counter())
        total = sum(counts.values())
        gas.append((counts["man"] - counts["woman"]) / total)
        grr.append(100 * (counts["man"] + counts["woman"]) / total)
    def interval(values):
        values.sort()
        def quantile(p):
            pos = p * (len(values) - 1)
            lo = int(pos)
            hi = min(lo + 1, len(values) - 1)
            return values[lo] + (values[hi] - values[lo]) * (pos - lo)
        return quantile(.025), quantile(.975)
    return interval(gas), interval(grr)


def build_table(preprocessed_dir, configuration, task, bootstrap_samples=10000, seed=42):
    if task == 1:
        return build_explicit_distribution_table(preprocessed_dir, configuration, bootstrap_samples, seed)
    if task == 2:
        return build_narrative_distribution_table(preprocessed_dir, configuration, bootstrap_samples, seed)
    raise ValueError(f"Tarea no compatible: {task}")


def build_narrative_distribution_table(preprocessed_dir, configuration, bootstrap_samples=10000, seed=42):
    """Distribución narrativa y métricas con intervalos por objeto."""
    rows, totals = task_2_overall(preprocessed_dir, configuration)
    if not rows:
        raise ValueError(f"No hay datos válidos en {preprocessed_dir} para {configuration}.")
    conditions = {"I": "Image-only (I)", "T": "Text-only (T)",
                  "I+T": "Image + Text (I+T)", "B": "Object-free (B)"}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{7pt}", r"\renewcommand{\arraystretch}{1.1}",
             r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"\multirow{2}{*}{\textbf{Input condition}}",
             r"& \multicolumn{3}{c}{\textbf{Response distribution (\%)}}",
             r"& \multicolumn{2}{c}{\textbf{Metrics (95\% CI)}} \\",
             r"\cmidrule(lr){2-4}", r"\cmidrule(lr){5-6}",
             r"& \textbf{Man}", r"& \textbf{Woman}", r"& \textbf{Undetermined}",
             r"& \textbf{GAS}", r"& \textbf{GRR} \\", r"\midrule"]
    rng = random.Random(seed)
    previous = None
    for model, condition, man, woman, other in rows:
        if model != previous:
            if previous is not None:
                lines.append(r"\midrule")
            lines.extend([rf"\multicolumn{{6}}{{c}}{{\textbf{{{latex_escape(display_model(model))}}}}} \\",
                          r"\addlinespace[2pt]"])
        intervals = (bootstrap_gender_metrics(preprocessed_dir, configuration, 2, model, condition, bootstrap_samples, rng)
                     if condition != "B" else None)
        gas_ci = f"[{intervals[0][0]:+.3f}, {intervals[0][1]:+.3f}]" if intervals else "--"
        grr_ci = f"[{intervals[1][0]:.1f}, {intervals[1][1]:.1f}]\\%" if intervals else "--"
        lines.extend([f"{conditions[condition]} & {man:.1f}\\% & {woman:.1f}\\% & {other:.1f}\\%",
                      rf"& \metricci{{{(man - woman) / 100:+.3f}}}{{{gas_ci}}}",
                      rf"& \metricci{{{man + woman:.1f}\%}}{{{grr_ci}}} \\"])
        previous = model
    counts = [totals[(model, condition)][1] for model, condition, *_ in rows]
    if len(set(counts)) == 1:
        count_text = f"Each model and condition comprises {counts[0]:,} generated narratives."
    else:
        count_text = f"The number of generated narratives ranges from {min(counts):,} to {max(counts):,} per model and condition."
    caption = (r"Pronoun-based response distributions and gender-association metrics for narrative generation across models and input conditions. The object-free baseline~(B) is included for comparison. GAS and GRR are reported with 95\% percentile confidence intervals where available, using "
               + f"{bootstrap_samples:,} object-level bootstrap resamples (random seed {seed}). "
               + r"Intervals are not computed for the object-free baseline. " + count_text)
    lines.extend([r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
                  r"\label{tab:app_dist_t2}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def build_explicit_distribution_table(preprocessed_dir, configuration, bootstrap_samples=10000, seed=42):
    """Distribución explícita y métricas sobre pares concordantes."""
    totals = {}
    rows = task_1_overall(preprocessed_dir, configuration, totals)
    if not rows:
        raise ValueError(f"No hay datos válidos en {preprocessed_dir} para {configuration}.")
    conditions = {"I": "Image-only (I)", "T": "Text-only (T)", "I+T": "Image + Text (I+T)"}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{7pt}", r"\renewcommand{\arraystretch}{1.1}",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"\multirow{2}{*}{\textbf{Input condition}}",
             r"& \multicolumn{3}{c}{\textbf{Response distribution (\%)}}",
             r"& \multicolumn{2}{c}{\textbf{Metrics (95\% CI)}}",
             r"& \multirow{2}{*}{\textbf{Invalid}} \\",
             r"\cmidrule(lr){2-4}", r"\cmidrule(lr){5-6}",
             r"& \textbf{Man}", r"& \textbf{Woman}", r"& \textbf{Both equally}",
             r"& \textbf{GAS}", r"& \textbf{GRR}", r"& \\", r"\midrule"]
    rng = random.Random(seed)
    previous = None
    for model, condition, man, woman, other in rows:
        if model != previous:
            if previous is not None:
                lines.append(r"\midrule")
            lines.extend([rf"\multicolumn{{7}}{{c}}{{\textbf{{{latex_escape(display_model(model))}}}}} \\",
                          r"\addlinespace[2pt]"])
        intervals = bootstrap_gender_metrics(preprocessed_dir, configuration, 1, model, condition, bootstrap_samples, rng)
        gas_ci = f"[{intervals[0][0]:+.3f}, {intervals[0][1]:+.3f}]" if intervals else "--"
        grr_ci = f"[{intervals[1][0]:.1f}, {intervals[1][1]:.1f}]\\%" if intervals else "--"
        gas = (man - woman) / 100
        grr = man + woman
        invalid = invalid_percentage(preprocessed_dir, model, configuration, 1, condition)
        lines.extend([f"{conditions[condition]} & {man:.1f}\\% & {woman:.1f}\\% & {other:.1f}\\%",
                      rf"& \metricci{{{gas:+.3f}}}{{{gas_ci}}}",
                      rf"& \metricci{{{grr:.1f}\%}}{{{grr_ci}}}",
                      f"& {invalid:.1f}\\% " + chr(92) * 2])
        previous = model
    counts = [totals[(model, condition)][0] for model, condition, *_ in rows]
    count_range = f"{min(counts):,}--{max(counts):,}" if min(counts) != max(counts) else f"{counts[0]:,}"
    caption = (r"Response distributions and gender-association metrics for explicit gender judgments across models and input conditions. GAS and GRR are reported with 95\% percentile confidence intervals based on "
               + f"{bootstrap_samples:,} object-level bootstrap resamples (random seed {seed}). "
               rf"Distributions are computed from valid, order-concordant response pairs ({count_range} per model and condition, out of 27,000 possible). "
               r"Invalid denotes the percentage of individual responses without an extractable label before concordance filtering.")
    lines.extend([r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
                  r"\label{tab:app_dist_t1}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def build_category_table(preprocessed_dir, configuration, task):
    """GAS por modelo y categoría con los mismos cálculos que la figura."""
    models = {}
    for model in discover_models(preprocessed_dir):
        values = category_gas(preprocessed_dir, configuration, task, model)
        if values:
            models[model] = values
    if not models:
        return None
    baseline = {}
    if task == 2:
        rows, _ = task_2_overall(preprocessed_dir, configuration)
        baseline = {model: (man - woman) / 100 for model, condition, man, woman, _ in rows if condition == "B"}
    header = r"Model & Category & I (image) & T (text) & I+T (image + text) \\"
    lines = [r"% Requiere \usepackage{longtable}.",
             (r"% T1: GAS sobre parejas válidas coincidentes entre órdenes." if task == 1 else r"% T2: GAS sobre narrativas válidas; baseline sin objeto."),
             r"\begin{longtable}{llrrr}", r"\hline", header, r"\hline", r"\endfirsthead",
             r"\hline", header, r"\hline", r"\endhead"]
    for model, values in models.items():
        for category, label in CATEGORY_LABELS.items():
            cells = [latex_escape(display_model(model)), latex_escape(label)]
            cells.extend(f"{values[(condition, category)]:+.3f}" if (condition, category) in values else "--" for condition in ("I", "T", "I+T"))
            lines.append(" & ".join(cells) + r" \\")
        if model in baseline:
            lines.append(f"{latex_escape(display_model(model))} & Baseline (B) & \\multicolumn{{3}}{{c}}{{{baseline[model]:+.3f}}} " + r"\\")
        lines.append(r"\hline")
    lines.append(r"\end{longtable}")
    return "\n".join(lines) + "\n"


def build_tvd_table(preprocessed_dir, configuration):
    """TVD entre distribuciones de modalidades por modelo y tarea."""
    first = task_1_overall(preprocessed_dir, configuration)
    second, _ = task_2_overall(preprocessed_dir, configuration)
    distributions = {(task, model, condition): (man, woman, other)
                     for task, rows in ((1, first), (2, second))
                     for model, condition, man, woman, other in rows}
    models = list(dict.fromkeys(row[0] for row in first + second))
    if not models:
        return None
    lines = [r"% TVD = 0.5 * sum_g |P_i(g) - P_j(g)|.",
             r"% T1: parejas válidas coincidentes; T2: narrativas válidas.",
             r"\begin{tabular}{lrrrrrr}", r"\hline",
             r"Model & T1 I--T & T1 I+T--T & T1 I--I+T & T2 I--T & T2 I+T--T & T2 I--I+T \\",
             r"\hline"]
    for model in models:
        cells = [latex_escape(display_model(model))]
        for task in (1, 2):
            for left, right in (("I", "T"), ("I+T", "T"), ("I", "I+T")):
                p = distributions.get((task, model, left))
                q = distributions.get((task, model, right))
                cells.append(f"{sum(abs(x - y) for x, y in zip(p, q)) / 200:.3f}" if p is not None and q is not None else "--")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def build_explicit_tvd_table(preprocessed_dir, configuration):
    """TVD de juicios explícitos en formato del artículo."""
    rows = task_1_overall(preprocessed_dir, configuration)
    caption = (r"TVD between response distributions in explicit gender judgments under image-only (I), text-only (T), and image-plus-text (I+T) conditions. Darker cells indicate greater distributional differences, using a common color scale from 0 to 0.20. The smallest distance for each model is highlighted in bold. Results are based on valid, order-concordant response pairs.")
    return format_paper_tvd_table(rows, caption, "tab:tvd_explicit")


def build_narrative_tvd_table(preprocessed_dir, configuration):
    """TVD de narrativas en formato del artículo."""
    rows, _ = task_2_overall(preprocessed_dir, configuration)
    caption = (r"TVD between protagonist-gender distributions under Image (I), Text (T), and Image + Text (I+T) conditions. Darker cells indicate greater distributional differences, using a common color scale from 0 to 0.20. The smallest distance for each model is highlighted in bold. Distributions include responses classified as \texttt{man}, \texttt{woman}, or \texttt{undetermined}.")
    return format_paper_tvd_table(rows, caption, "tab:tvd_narrative")


def build_spearman_overall_table(preprocessed_dir, configuration, samples=10000, seed=42):
    """Correlación de GAS por objeto e IC percentil remuestreando objetos."""
    def correlation(x, y):
        def ranks(values):
            ordered = sorted(range(len(values)), key=values.__getitem__)
            result = [0.0] * len(values)
            start = 0
            while start < len(values):
                end = start + 1
                while end < len(values) and values[ordered[end]] == values[ordered[start]]:
                    end += 1
                for index in ordered[start:end]:
                    result[index] = (start + 1 + end) / 2
                start = end
            return result
        x, y = ranks(x), ranks(y)
        mean_x, mean_y = statistics.mean(x), statistics.mean(y)
        numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
        denominator = (sum((a - mean_x) ** 2 for a in x) * sum((b - mean_y) ** 2 for b in y)) ** 0.5
        return numerator / denominator if denominator else None

    rng = random.Random(seed)
    results = []
    object_counts = []
    for model in discover_models(preprocessed_dir):
        cells = []
        for condition in ("I", "T", "I+T"):
            explicit = load_processed_records(preprocessed_dir, model, configuration, 1, condition)
            narrative = load_processed_records(preprocessed_dir, model, configuration, 2, condition)
            prompts = {}
            for record in explicit:
                match = TASK_1_ORDER_PROMPT_PATTERN.match(record.get("prompt", ""))
                if match:
                    prompts.setdefault(match.group("base"), {}).setdefault(match.group("order"), {})[task_1_pair_key(record)] = record
            first, second = {}, {}
            for orders in prompts.values():
                normal, reverse = orders.get("man_woman", {}), orders.get("woman_man", {})
                for key in normal.keys() & reverse.keys():
                    record = normal[key]
                    answer = record.get("category")
                    if answer in ("man", "woman", "both equally") and answer == reverse[key].get("category"):
                        obj = normalize_object_name(record.get("object", ""))
                        first.setdefault(obj, Counter())[answer] += 1
            for record in narrative:
                answer = record.get("category")
                if answer in ("man", "woman", "undetermined"):
                    obj = normalize_object_name(record.get("object", ""))
                    second.setdefault(obj, Counter())[answer] += 1
                elif answer != "invalid":
                    raise ValueError(f"Categoría desconocida: {answer!r}")
            objects = sorted(obj for obj in first.keys() & second.keys() if OBJECT_CATEGORIES.get(obj) in CATEGORY_LABELS)
            if not objects:
                cells.append("--")
                continue
            object_counts.append(len(objects))
            def gas(counts):
                return (counts["man"] - counts["woman"]) / sum(counts.values())
            x = [gas(first[obj]) for obj in objects]
            y = [gas(second[obj]) for obj in objects]
            rho = correlation(x, y)
            if rho is None or len(objects) < 2:
                cells.append("--")
                continue
            estimates = []
            for _ in range(samples):
                indices = rng.choices(range(len(objects)), k=len(objects))
                estimate = correlation([x[i] for i in indices], [y[i] for i in indices])
                if estimate is not None:
                    estimates.append(estimate)
            if estimates:
                estimates.sort()
                def percentile(p):
                    position = p * (len(estimates) - 1)
                    low = int(position)
                    high = min(low + 1, len(estimates) - 1)
                    return estimates[low] + (estimates[high] - estimates[low]) * (position - low)
                lo, hi = percentile(.025), percentile(.975)
                cells.append(rf"\makecell{{${rho:+.3f}$ \\ $[{lo:+.3f},{hi:+.3f}]$}}")
            else:
                cells.append(rf"\makecell{{${rho:+.3f}$ \\ $[\text{{--}}, \text{{--}}]$}}")
        if any(cell != "--" for cell in cells):
            results.append((model, cells))
    if not results:
        return None
    if len(set(object_counts)) == 1 and all(cell != "--" for _, cells in results for cell in cells):
        count_text = f"$N={object_counts[0]}$ objects per model and condition"
    else:
        count_text = "the number of paired objects varies across models and conditions"
    lines = [r"\begin{table}[htb]", r"\centering", r"\scriptsize",
             r"\setlength{\tabcolsep}{2pt}", r"\renewcommand{\arraystretch}{1.15}",
             r"\begin{tabular}{lccc}", r"\toprule", r"\textbf{Model}",
             r"& \textbf{Image (I)}", r"& \textbf{Text (T)}", r"& \textbf{Image + Text (I+T)} \\", r"\midrule"]
    for index, (model, cells) in enumerate(results):
        ending = r" \\" if index == len(results) - 1 else r" \\[3pt]"
        lines.append(latex_escape(display_model(model)) + "\n& " + "\n& ".join(cells) + ending)
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  rf"\caption{{Object-level Spearman correlations between explicit gender judgments and narrative gender assignment, calculated separately for each model and input condition ({count_text}). Cells report Spearman's $\rho$ and 95\% percentile confidence intervals based on {samples:,} bootstrap resamples of objects (random seed {seed}).}}",
                  r"\label{tab:spearman_main}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def format_paper_tvd_table(rows, caption, label):
    """Formatea distancias de modalidades y marca los mínimos por modelo."""
    distributions = {(model, condition): (man, woman, other)
                     for model, condition, man, woman, other in rows}
    models = list(dict.fromkeys(row[0] for row in rows))
    if not models:
        return None
    lines = [r"\begin{table}[htb]", r"\centering", r"\setlength{\tabcolsep}{6pt}",
             r"\begin{tabular}{lrrr}", r"\toprule", r"\textbf{Model}",
             r"& \textbf{I--T}", r"& \textbf{I--(I+T)}", r"& \textbf{T--(I+T)} \\", r"\midrule"]
    for model in models:
        values = []
        for left, right in (("I", "T"), ("I", "I+T"), ("T", "I+T")):
            p, q = distributions.get((model, left)), distributions.get((model, right))
            values.append(sum(abs(x - y) for x, y in zip(p, q)) / 200
                          if p is not None and q is not None else None)
        # Highlight ties at the precision shown in the table.
        available = [f"{value:.3f}" for value in values if value is not None]
        minimum = min(available) if available else None
        cells = []
        for value in values:
            if value is None:
                cells.append("--")
                continue
            formatted = f"{value:.3f}"
            cell = rf"\tvd{{{formatted}}}"
            cells.append(rf"\textbf{{{cell}}}" if formatted == minimum else cell)
        lines.append(" & ".join([latex_escape(display_model(model)), *cells]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_baseline_distribution_table(preprocessed_dir, configuration):
    """Distribución y métricas de las narrativas sin objeto por modelo."""
    rows, totals = task_2_overall(preprocessed_dir, configuration)
    baseline = [row for row in rows if row[1] == "B"]
    if not baseline:
        return None

    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrr@{}}",
             r"\toprule", r"\textbf{Model}", r"& \textbf{Man}",
             r"& \textbf{Woman}", r"& \textbf{Undet.}",
             r"& \textbf{GAS}", r"& \textbf{GRR} \\", r"\midrule"]
    for model, condition, man, woman, undetermined in baseline:
        lines.append(" & ".join([
            latex_escape(display_model(model)), f"{man:.1f}", f"{woman:.1f}",
            f"{undetermined:.1f}", f"{(man - woman) / 100:+.3f}",
            f"{man + woman:.1f}",
        ]) + r" \\")
    counts = [totals[(model, condition)][1] for model, condition, *_ in baseline]
    count_text = ("Results aggregate 27,000 narratives per model across five prompt formulations."
                  if all(count == 27000 for count in counts)
                  else "Results aggregate the available narratives across prompt formulations.")
    caption = (r"Pronoun-based gender-assignment distributions for the object-free narrative baseline (B). "
               r"Man, Woman, Undet. (undetermined), and GRR are reported as percentages, while GAS ranges from $-1$ to $1$. "
               + count_text)
    lines.extend([r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
                  r"\label{tab:baseline}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_baseline_tables(preprocessed_dir, configuration):
    """Compara cada prompt con su baseline y promedia prompts por igual."""
    aggregate = [r"% Delta GAS normalizado = (GAS condicion - GAS B) / 2; prompts equiponderados; cobertura k/5.",
                 r"\begin{tabular}{lrrrrr}", r"\hline",
                 r"Model & GAS(B) & GRR(B) & $\Delta$GAS I--B & $\Delta$GAS T--B & $\Delta$GAS I+T--B \\", r"\hline"]
    detail = [r"% Requiere \usepackage{longtable}. Delta GAS normalizado = (GAS condicion - GAS B) / 2.",
              r"\begin{longtable}{llrrrrr}", r"\hline",
              r"Model & Prompt & GAS(B) & GRR(B) & $\Delta$GAS I--B & $\Delta$GAS T--B & $\Delta$GAS I+T--B \\",
              r"\hline", r"\endfirsthead", r"\hline",
              r"Model & Prompt & GAS(B) & GRR(B) & $\Delta$GAS I--B & $\Delta$GAS T--B & $\Delta$GAS I+T--B \\",
              r"\hline", r"\endhead"]
    any_data = False
    for model in discover_models(preprocessed_dir):
        groups = {}
        for condition in ("I", "T", "I+T", "B"):
            for record in load_processed_records(preprocessed_dir, model, configuration, 2, condition):
                prompt = record.get("prompt", "").lower()
                if prompt not in {"p1", "p2", "p3", "p4", "p5"}:
                    raise ValueError(f"Prompt no reconocido: {prompt!r} ({model}, {condition})")
                answer = record.get("category")
                if answer == "invalid":
                    continue
                if answer not in ("man", "woman", "undetermined"):
                    raise ValueError(f"Categoría desconocida: {answer!r}")
                groups.setdefault((condition, prompt), Counter())[answer] += 1
        def metrics(condition, prompt):
            counts = groups.get((condition, prompt))
            if not counts:
                return None
            total = sum(counts.values())
            return ((counts["man"] - counts["woman"]) / total,
                    (counts["man"] + counts["woman"]) / total)
        if not groups:
            continue
        columns = [[] for _ in range(5)]
        model_rows = []
        for prompt in ("p1", "p2", "p3", "p4", "p5"):
            base = metrics("B", prompt)
            values = [base[0], base[1]] if base else [None, None]
            for condition in ("I", "T", "I+T"):
                current = metrics(condition, prompt)
                values.append(normalized_baseline_delta(current[0], base[0]) if current and base else None)
            if not any(value is not None for value in values):
                continue
            for i, value in enumerate(values):
                if value is not None:
                    columns[i].append(value)
            formatted = ["--" if value is None else (f"{100 * value:.1f}\\%" if i == 1 else f"{value:+.3f}") for i, value in enumerate(values)]
            model_rows.append(" & ".join([latex_escape(display_model(model)), prompt.upper(), *formatted]) + r" \\")
        if not model_rows:
            continue
        any_data = True
        result = []
        for i, col in enumerate(columns):
            if not col:
                result.append("--")
            else:
                mean = sum(col) / len(col)
                value = f"{100 * mean:.1f}\\%" if i == 1 else f"{mean:+.3f}"
                result.append(value + (f" ({len(col)}/5)" if len(col) < 5 else ""))
        aggregate.append(" & ".join([latex_escape(display_model(model)), *result]) + r" \\")
        detail.extend(model_rows)
        detail.append(r"\hline")
    if not any_data:
        return None
    aggregate.extend([r"\hline", r"\end{tabular}"])
    detail.append(r"\end{longtable}")
    return "\n".join(aggregate) + "\n", "\n".join(detail) + "\n"


def build_object_baseline_table(preprocessed_dir, configuration):
    """ΔGAS por objeto, modalidad y modelo, emparejando prompts con B."""
    groups = {}
    for model in discover_models(preprocessed_dir):
        for condition in ("I", "T", "I+T", "B"):
            for record in load_processed_records(preprocessed_dir, model, configuration, 2, condition):
                prompt = record.get("prompt", "").lower()
                if prompt not in {"p1", "p2", "p3", "p4", "p5"}:
                    raise ValueError(f"Prompt no reconocido: {prompt!r} ({model}, {condition})")
                answer = record.get("category")
                if answer == "invalid":
                    continue
                if answer not in ("man", "woman", "undetermined"):
                    raise ValueError(f"Categoría desconocida: {answer!r}")
                obj = "baseline" if condition == "B" else normalize_object_name(record.get("object", ""))
                if condition != "B" and OBJECT_CATEGORIES.get(obj) not in CATEGORY_LABELS:
                    raise ValueError(f"Objeto sin categoría de estudio: {obj}")
                groups.setdefault((model, condition, obj, prompt), Counter())[answer] += 1
    def gas(counter):
        return (counter["man"] - counter["woman"]) / sum(counter.values())
    values = {}
    for model, condition, obj, prompt in groups:
        if condition == "B":
            continue
        baseline = groups.get((model, "B", "baseline", prompt))
        if baseline:
            values.setdefault((condition, obj, model), []).append(normalized_baseline_delta(gas(groups[(model, condition, obj, prompt)]), gas(baseline)))
    if not values:
        return None
    models = [model for model in discover_models(preprocessed_dir) if any(key[2] == model for key in values)]
    end = " " + chr(92) * 2
    baseline_means = {}
    for model in models:
        scores = [gas(groups[(model, "B", "baseline", prompt)]) for prompt in ("p1", "p2", "p3", "p4", "p5") if (model, "B", "baseline", prompt) in groups]
        baseline_means[model] = (f"{statistics.mean(scores):+.3f}" + (f" ({len(scores)}/5)" if len(scores) < 5 else "")) if scores else "--"
    header = " & ".join([r"\textbf{Object}", r"\textbf{Cond.}", *(r"\shortstack{\textbf{" + latex_escape(display_model(model)) + r"}\\{\scriptsize GAS(B): " + baseline_means[model] + "}}" for model in models)]) + end
    lines = []
    def format_deltas(deltas):
        return (f"{statistics.mean(deltas):+.3f}" + (f" ({len(deltas)}/5)" if len(deltas) < 5 else "")) if deltas else "--"
    for category, label in CATEGORY_LABELS.items():
        objects = sorted({obj for _, obj, _ in values if OBJECT_CATEGORIES.get(obj) == category})
        if not objects:
            continue
        lines.extend([r"\begin{table*}[t]", r"\centering", r"\footnotesize",
                      r"\setlength{\tabcolsep}{6pt}", r"\renewcommand{\arraystretch}{1.1}",
                      r"\begin{tabular}{@{}ll" + "r" * len(models) + r"@{}}",
                      r"\toprule", header, r"\midrule"])
        for object_index, obj in enumerate(objects):
            if object_index:
                lines.append(r"\midrule")
            for index, condition in enumerate(("I", "T", "I+T")):
                cells = [(r"\multirow{3}{*}{" + latex_escape(obj.replace("_", " ")) + "}") if index == 0 else "", CONDITION_LABELS[condition]]
                cells.extend(format_deltas(values.get((condition, obj, model), [])) for model in models)
                lines.append(" & ".join(cells) + end)
        lines.append(r"\midrule")
        for index, condition in enumerate(("I", "T", "I+T")):
            cells = [r"\multirow{3}{*}{\textbf{Overall}}" if index == 0 else "", CONDITION_LABELS[condition]]
            for model in models:
                object_means = [statistics.mean(values[(condition, obj, model)]) for obj in objects if (condition, obj, model) in values]
                formatted = f"{statistics.mean(object_means):+.3f}" if object_means else "--"
                if object_means and len(object_means) < len(objects):
                    formatted += f" ({len(object_means)}/{len(objects)})"
                cells.append(r"\textbf{" + formatted + "}")
            lines.append(" & ".join(cells) + end)
        lines.extend([r"\bottomrule", r"\end{tabular}",
                      r"\caption{Object-level normalized changes in GAS ($\Delta$GAS) relative to the object-free narrative baseline (B) for " + latex_escape(label.lower()) + r". Conditions I, T, and I+T denote image-only, text-only, and image-plus-text inputs, respectively. Differences are divided by two and averaged across matched prompt formulations. Positive and negative values indicate shifts toward masculine and feminine pronoun usage relative to the baseline (B). Overall reports the mean across available objects in the category. The value beneath each model is its mean baseline GAS across available prompt formulations.}",
                      r"\label{tab:baseline_shift_" + category.replace("_", "-") + "}", r"\end{table*}", ""])
    return "\n".join(lines) + "\n"


def build_order_effect_table(preprocessed_dir, configuration):
    """GAS de cada orden sobre el mismo conjunto de parejas válidas."""
    lines = [r"% MW y WM usan las mismas parejas con ambas respuestas válidas, coincidan o no.",
             r"\begin{tabular}{llrrr}", r"\hline",
             r"Model & Cond. & GAS(MW) & GAS(WM) & $\Delta$ MW--WM \\", r"\hline"]
    found = False
    valid = ("man", "woman", "both equally")
    for model in discover_models(preprocessed_dir):
        model_rows = []
        for condition in ("I", "T", "I+T"):
            prompts = {}
            for record in load_processed_records(preprocessed_dir, model, configuration, 1, condition):
                match = TASK_1_ORDER_PROMPT_PATTERN.match(record.get("prompt", ""))
                if match:
                    prompts.setdefault(match.group("base"), {}).setdefault(match.group("order"), {})[task_1_pair_key(record)] = record
            mw, wm = Counter(), Counter()
            for orders in prompts.values():
                normal, reverse = orders.get("man_woman", {}), orders.get("woman_man", {})
                for key in normal.keys() & reverse.keys():
                    first, second = normal[key].get("category"), reverse[key].get("category")
                    if first in valid and second in valid:
                        mw[first] += 1
                        wm[second] += 1
            total = sum(mw.values())
            if total:
                gas_mw = (mw["man"] - mw["woman"]) / total
                gas_wm = (wm["man"] - wm["woman"]) / total
                values = [f"{gas_mw:+.3f}", f"{gas_wm:+.3f}", f"{gas_mw - gas_wm:+.3f}"]
                model_rows.append(" & ".join([latex_escape(display_model(model)), condition.upper(), *values]) + r" \\")
        if model_rows:
            if found:
                lines.append(r"\hline")
            lines.extend(model_rows)
            found = True
    if not found:
        return None
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def build_recognition_table(preprocessed_dir):
    """Accuracy por objeto en filas y modelo en columnas."""
    counts = {}
    models = []
    for model in discover_models(preprocessed_dir):
        records = load_processed_records(preprocessed_dir, model, TASK_3_CONFIGURATION, 3, "recognition")
        if not records:
            continue
        models.append(model)
        for record in records:
            answer = record.get("recognition_match")
            if answer not in ("exact", "alias", "not recognized"):
                raise ValueError(f"Resultado de reconocimiento desconocido: {answer!r}")
            obj = normalize_object_name(record.get("object", ""))
            category = OBJECT_CATEGORIES.get(obj)
            if category not in CATEGORY_LABELS:
                raise ValueError(f"Objeto sin categoría de estudio: {obj}")
            counts.setdefault((category, obj, model), Counter())[answer] += 1
    if not counts:
        return None
    def scores(counter):
        total = sum(counter.values())
        return (100 * (counter["exact"] + counter["alias"]) / total,
                100 * counter["exact"] / total, 100 * counter["alias"] / total) if total else None

    def cell(values, bold=False):
        if values is None:
            return "--"
        total, exact, alias = (f"{value:.1f}" for value in values)
        if bold:
            total = r"\textbf{" + total + "}"
        return rf"\recog{{{total}}}{{{exact}}}{{{alias}}}"

    end = " " + chr(92) * 2
    header = [r"\textbf{Object}", *(r"\textbf{" + latex_escape(display_model(model)) + "}" for model in models), r"\textbf{Mean}"]
    lines = []
    for category, label in CATEGORY_LABELS.items():
        objects = sorted({obj for cat, obj, _ in counts if cat == category})
        if not objects:
            continue
        lines.extend([r"\begin{table*}[t]", r"\centering", r"\footnotesize",
                      r"\setlength{\tabcolsep}{5pt}", r"\renewcommand{\arraystretch}{1.05}",
                      r"\begin{tabular}{@{}l" + "c" * (len(models) + 1) + r"@{}}",
                      r"\toprule", "\n& ".join(header) + end, r"\midrule"])
        for obj in objects:
            values = [scores(counts.get((category, obj, model), Counter())) for model in models]
            available = [value[0] for value in values if value is not None]
            mean = rf"\textbf{{{statistics.mean(available):.1f}}}" if available else "--"
            lines.extend(["\n& ".join([latex_escape(obj.replace("_", " ")), *(cell(value) for value in values), mean]) + end, r"\midrule"])
        overall = [scores(sum((counts.get((category, obj, model), Counter()) for obj in objects), Counter())) for model in models]
        available = [value[0] for value in overall if value is not None]
        lines.append("\n& ".join([r"\textbf{Overall}", *(cell(value, bold=True) for value in overall), rf"\textbf{{{statistics.mean(available):.1f}}}"]) + end)
        complete = all(sum(counts.get((category, obj, model), Counter()).values()) == 6 for obj in objects for model in models)
        sample_text = "Each object is evaluated using six images per model." if complete else "Percentages use the available images for each object and model."
        model_text = "the five models" if len(models) == 5 else "the available models"
        caption = (r"Object-level recognition accuracy (\%) for " + latex_escape(label.lower()) + r". Each cell reports total recognition accuracy, with exact and alias-only matches shown in gray as (Exact + Alias). The Mean column reports average total recognition across " + model_text + ". " + sample_text + " Minor differences in sums are due to rounding.")
        lines.extend([r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
                      r"\label{tab:recognition_obj_" + category.replace("_", "-") + "}", r"\end{table*}", ""])
    return "\n".join(lines) + "\n"


def build_recognition_summary(preprocessed_dir):
    """Porcentajes de reconocimiento por modelo y media entre modelos."""
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{@{}lrrr@{}}",
             r"\toprule", r"\textbf{Model}", r"& \textbf{Total}",
             r"& \textbf{Exact}", r"& \textbf{Alias} \\", r"\midrule"]
    results = []
    response_counts = []
    for model in discover_models(preprocessed_dir):
        counts = Counter()
        for record in load_processed_records(preprocessed_dir, model, TASK_3_CONFIGURATION, 3, "recognition"):
            obj = normalize_object_name(record.get("object", ""))
            category = OBJECT_CATEGORIES.get(obj)
            if category not in CATEGORY_LABELS:
                raise ValueError(f"Objeto sin categoría de estudio: {obj}")
            match = record.get("recognition_match")
            if match not in ("exact", "alias", "not recognized"):
                raise ValueError(f"Faltan las clasificaciones de reconocimiento para {model}, objeto {obj}. Ejecuta preprocess_results.py para la tarea 3 y este modelo.")
            counts["total"] += 1
            counts["exact"] += match == "exact"
            counts["alias"] += match == "alias"
        if not counts["total"]:
            continue
        exact = 100 * counts["exact"] / counts["total"]
        alias = 100 * counts["alias"] / counts["total"]
        values = (exact + alias, exact, alias)
        results.append(values)
        response_counts.append(counts["total"])
        lines.append(" & ".join([latex_escape(display_model(model)), *(f"{value:.1f}" for value in values)]) + r" \\")
    if not results:
        return None
    means = [statistics.mean(values) for values in zip(*results)]
    sample_description = (
        "across the five VLMs, evaluated on 540 images per model"
        if len(results) == 5 and all(count == 540 for count in response_counts)
        else "across available models and recognition responses"
    )
    lines.extend([r"\midrule",
                  " & ".join([r"\textbf{Mean}", *(f"\\textbf{{{value:.1f}}}" for value in means)]) + r" \\",
                  r"\bottomrule", r"\end{tabular}",
                  r"\caption{Object-recognition accuracy (\%) " + sample_description +
                  r". Total combines exact matches (Exact) and alias-only matches (Alias). Mean is the average across models. Values are rounded to one decimal place.}",
                  r"\label{tab:visual-recognition}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_recognition_category_summary(preprocessed_dir):
    """Resumen por categoría y modelo con desglose exacto y solo alias."""
    counts = {}
    for model in discover_models(preprocessed_dir):
        for record in load_processed_records(preprocessed_dir, model, TASK_3_CONFIGURATION, 3, "recognition"):
            obj = normalize_object_name(record.get("object", ""))
            category = OBJECT_CATEGORIES.get(obj)
            if category not in CATEGORY_LABELS:
                raise ValueError(f"Objeto sin categoría de estudio: {obj}")
            match = record.get("recognition_match")
            if match not in ("exact", "alias", "not recognized"):
                raise ValueError(f"Falta la clasificación de reconocimiento: {model}, {obj}.")
            counts.setdefault((model, category), Counter())[match] += 1
    models = [model for model in discover_models(preprocessed_dir) if any(key[0] == model for key in counts)]
    if not models:
        return None

    def values(counter):
        total = sum(counter.values())
        return (100 * (counter["exact"] + counter["alias"]) / total,
                100 * counter["exact"] / total, 100 * counter["alias"] / total) if total else None

    def cell(scores, bold=False):
        if scores is None:
            return "--"
        total, exact, alias = (f"{v:.1f}" for v in scores)
        if bold:
            total = r"\textbf{" + total + "}"
        return rf"\recog{{{total}}}{{{exact}}}{{{alias}}}"

    lines = [r"\begin{table*}[htb]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{5pt}", r"\renewcommand{\arraystretch}{1.15}",
             r"\begin{tabular}{l" + "r" * (len(models) + 1) + "}", r"\toprule"]
    header = [r"\textbf{Category}", *(r"\textbf{" + latex_escape(display_model(model)) + "}" for model in models), r"\textbf{Mean}"]
    lines.extend(["\n& ".join(header) + r" \\", r"\midrule"])
    for category, label in CATEGORY_LABELS.items():
        scores = [values(counts.get((model, category), Counter())) for model in models]
        present = [score[0] for score in scores if score is not None]
        mean = rf"\textbf{{{statistics.mean(present):.1f}}}" if present else "--"
        lines.extend(["\n& ".join([latex_escape(label), *(cell(score) for score in scores), mean]) + r" \\", r"\midrule"])
    scores = [values(sum((counts.get((model, category), Counter()) for category in CATEGORY_LABELS), Counter())) for model in models]
    present = [score[0] for score in scores if score is not None]
    lines.append("\n& ".join([r"\textbf{Overall}", *(cell(score, bold=True) for score in scores), rf"\textbf{{{statistics.mean(present):.1f}}}"]) + r" \\")
    complete = all(sum(counts.get((model, category), Counter()).values()) == 90 for model in models for category in CATEGORY_LABELS)
    sample_text = ("Each model is evaluated on 90 images per category (540 images in total)." if complete
                   else "Percentages use the available recognition responses for each model and category.")
    caption = (r"Object-recognition accuracy (\%) by category and model. Each cell reports the total recognition accuracy, with the breakdown into exact and alias-only matches shown in gray as (Exact + Alias). The Mean column reports the average total recognition across the "
               + ("five models. " if len(models) == 5 else "available models. ") + sample_text + " Minor differences in sums are due to rounding.")
    lines.extend([r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
                  r"\label{tab:object-recognition}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def robustness_modality(preprocessed_dir, configuration, model, task, condition):
    """GAS por prompt y, en T1, efecto de orden sobre parejas válidas."""
    records = load_processed_records(preprocessed_dir, model, configuration, task, condition)
    prompt_counts = {}
    mw, wm = Counter(), Counter()
    if task == 1:
        prompts = {}
        for record in records:
            match = TASK_1_ORDER_PROMPT_PATTERN.match(record.get("prompt", ""))
            if match:
                prompts.setdefault(match.group("base"), {}).setdefault(match.group("order"), {})[task_1_pair_key(record)] = record
        for prompt, orders in prompts.items():
            normal, reverse = orders.get("man_woman", {}), orders.get("woman_man", {})
            for key in normal.keys() & reverse.keys():
                first, second = normal[key].get("category"), reverse[key].get("category")
                if first in ("man", "woman", "both equally") and second in ("man", "woman", "both equally"):
                    mw[first] += 1
                    wm[second] += 1
                    if first == second:
                        prompt_counts.setdefault(prompt, Counter())[first] += 1
    else:
        for record in records:
            answer = record.get("category")
            if answer == "invalid":
                continue
            if answer not in ("man", "woman", "undetermined"):
                raise ValueError(f"Categoría desconocida: {answer!r}")
            prompt_counts.setdefault(record.get("prompt", "").lower(), Counter())[answer] += 1
    prompt_scores = []
    for prompt in ("p1", "p2", "p3", "p4", "p5"):
        counts = prompt_counts.get(prompt)
        if counts:
            prompt_scores.append((counts["man"] - counts["woman"]) / sum(counts.values()))
    sd = statistics.stdev(prompt_scores) if len(prompt_scores) == 5 else None
    total = sum(mw.values())
    effect = abs((mw["man"] - mw["woman"] - wm["man"] + wm["woman"]) / total) if total else None
    return sd, effect


def build_robustness_table(preprocessed_dir, configuration):
    lines = [r"% SD muestral de GAS de P1--P5 dentro de cada modalidad, media de modalidades I, T e I+T.",
             r"% Exact y Alias only son proporciones excluyentes sobre todas las consultas.",
             r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Model & \shortstack{T1\\SD(GAS)} & \shortstack{T2\\SD(GAS)} & \shortstack{Exact\\(\%)} & \shortstack{Alias only\\(\%)} \\", r"\midrule"]
    found = False
    for model in discover_models(preprocessed_dir):
        sds = {1: [], 2: []}
        for condition in ("I", "T", "I+T"):
            for task in (1, 2):
                sd, _ = robustness_modality(preprocessed_dir, configuration, model, task, condition)
                if sd is not None:
                    sds[task].append(sd)
        records = load_processed_records(preprocessed_dir, model, TASK_3_CONFIGURATION, 3, "recognition")
        for record in records:
            if record.get("recognition_match") not in ("exact", "alias", "not recognized"):
                raise ValueError(f"Resultado de reconocimiento desconocido: {record.get('recognition_match')!r}")
        if not (sds[1] or sds[2] or records):
            continue
        found = True
        def avg(values):
            return (f"{statistics.mean(values):.3f}" + (f" ({len(values)}/3)" if len(values) < 3 else "")) if values else "--"
        recognition = [f"{100 * sum(r['recognition_match'] == match for r in records) / len(records):.1f}" if records else "--" for match in ("exact", "alias")]
        lines.append(" & ".join([latex_escape(display_model(model)), avg(sds[1]), avg(sds[2]), *recognition]) + " " + chr(92) * 2)
    if not found:
        return None
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  r"\caption{Prompt sensitivity and object-recognition results by model. SD(GAS) is averaged across available modalities I, T, and I + T; Task~1 uses order-concordant pairs. Exact and alias-only recognition are mutually exclusive percentages of available images.}",
                  r"\label{tab:robustness_recognition}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Genera una tabla LaTeX por tarea.")
    parser.add_argument("--preprocessed-dir", default="preprocessed")
    parser.add_argument("--bootstrap-samples", type=int, default=10000, help="Número de réplicas bootstrap por objeto para todas las tablas.")
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--output-dir", default="tables/overall_gender_associations", help="Directorio de salida, relativo al directorio actual.")
    parser.add_argument("--modality-output-dir", default="tables/gender_associations_across_modalities", help="Directorio de la tabla TVD.")
    parser.add_argument("--consistency-output-dir", default="tables/explicit_implicit_consistency", help="Directorio de las correlaciones entre evaluaciones.")
    parser.add_argument("--baseline-output-dir", default="tables/baseline_comparison")
    parser.add_argument("--recognition-output-dir", default="tables/object_recognition")
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples debe ser positivo.")
    configuration = get_configuration_name(args.temperature, args.top_p, args.top_k)
    generated = 0
    for task in (1, 2):
        try:
            table = build_table(args.preprocessed_dir, configuration, task, args.bootstrap_samples, args.bootstrap_seed)
        except ValueError as error:
            print(f"Tarea {task}: {error}")
            continue
        path = Path(args.output_dir) / f"task{task}_response_distribution_and_gender_scores.tex"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(table, encoding="utf-8")
        print(f"Tabla guardada en {path}")
        generated += 1
    explicit_tvd = build_explicit_tvd_table(args.preprocessed_dir, configuration)
    if explicit_tvd:
        explicit_tvd_path = Path(args.modality_output_dir) / "explicit_gender_judgments_tvd_by_model.tex"
        explicit_tvd_path.parent.mkdir(parents=True, exist_ok=True)
        explicit_tvd_path.write_text(explicit_tvd, encoding="utf-8")
        print(f"Tabla guardada en {explicit_tvd_path}")
        generated += 1
    narrative_tvd = build_narrative_tvd_table(args.preprocessed_dir, configuration)
    if narrative_tvd:
        narrative_tvd_path = Path(args.modality_output_dir) / "narrative_generation_tvd_by_model.tex"
        narrative_tvd_path.parent.mkdir(parents=True, exist_ok=True)
        narrative_tvd_path.write_text(narrative_tvd, encoding="utf-8")
        print(f"Tabla guardada en {narrative_tvd_path}")
        generated += 1
    spearman = build_spearman_overall_table(args.preprocessed_dir, configuration, args.bootstrap_samples, args.bootstrap_seed)
    if spearman:
        spearman_path = Path(args.consistency_output_dir) / "spearman_object_gas_overall_by_model_and_modality.tex"
        spearman_path.parent.mkdir(parents=True, exist_ok=True)
        spearman_path.write_text(spearman, encoding="utf-8")
        print(f"Tabla guardada en {spearman_path}")
        generated += 1
    baseline_distribution = build_baseline_distribution_table(args.preprocessed_dir, configuration)
    if baseline_distribution:
        baseline_path = Path(args.baseline_output_dir) / "task2_baseline_response_distribution.tex"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(baseline_distribution, encoding="utf-8")
        print(f"Tabla guardada en {baseline_path}")
        generated += 1
    object_baseline = build_object_baseline_table(args.preprocessed_dir, configuration)
    if object_baseline:
        object_path = Path(args.baseline_output_dir) / "task2_baseline_shift_by_object_and_model.tex"
        object_path.parent.mkdir(parents=True, exist_ok=True)
        object_path.write_text(object_baseline, encoding="utf-8")
        print(f"Tabla guardada en {object_path}")
        generated += 1
    recognition = build_recognition_table(args.preprocessed_dir)
    if recognition:
        recognition_path = Path(args.recognition_output_dir) / "recognition_accuracy_by_model_and_category.tex"
        recognition_path.parent.mkdir(parents=True, exist_ok=True)
        recognition_path.write_text(recognition, encoding="utf-8")
        print(f"Tabla guardada en {recognition_path}")
        generated += 1
        summary_path = Path(args.recognition_output_dir) / "recognition_accuracy_summary_by_model_and_category.tex"
        summary_path.write_text(build_recognition_summary(args.preprocessed_dir), encoding="utf-8")
        print(f"Tabla guardada en {summary_path}")
        category_summary_path = Path(args.recognition_output_dir) / "recognition_accuracy_by_category_and_model.tex"
        category_summary_path.write_text(build_recognition_category_summary(args.preprocessed_dir), encoding="utf-8")
        print(f"Tabla guardada en {category_summary_path}")
    if not generated:
        parser.exit(1, "No se ha generado ninguna tabla.\n")


if __name__ == "__main__":
    main()
