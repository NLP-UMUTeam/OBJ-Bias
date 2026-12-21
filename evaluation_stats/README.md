# 📈 Evaluation statistics

This folder contains the preprocessing and statistical analysis for the three
evaluations. It reads raw JSON outputs from `../results/`, classifies model
responses, and generates LaTeX tables and PDF figures.

Run the commands below from the repository root. First extract the result
archives as described in `../results/README.md`. The examples use
`results/unpacked/` for the raw outputs and `results/preprocessed/` for the
processed records.

## 📄 Files

| File | Purpose | Main outputs |
| --- | --- | --- |
| `preprocess_results.py` | Classifies the raw responses for one model and task. | `results.jsonl` and `progress.json` per configuration. |
| `common.py` | Shared category mapping, result loading, pairing, and helper functions. | Used by the other scripts. |
| `tables.py` | Calculates response distributions, gender scores, modality comparisons, baseline shifts, and recognition results. | LaTeX tables. |
| `plots.py` | Visualizes response distributions, category-level associations, prompt sensitivity, and baseline shifts. | PDF figures. |
| `assets/emoji/` | Category icons used in the baseline comparison figure. | Used by `plots.py`. |

Object categories are read from `../dataset/final_images.tsv`, the selected-image
manifest shared with dataset reconstruction.

## 🔗 Expected input layout

Extract the released archives to a common results root. The raw files are
organized as:

```text
results/unpacked/
├── task_1/<I|T|I+T>/<model>/<configuration>/<prompt>/...
├── task_2/<I|T|I+T|B>/<model>/<configuration>/<prompt>/...
└── task_3/recognition/<model>/<configuration>/<prompt>/...
```

Individual responses are stored as `seed_<seed>.json` files under object and,
for image-based inputs, image directories. The configuration is formatted as
`<temperature>_<top-p>_<top-k>`: the reported gender-association runs use
`1.0_1.0_0`, and recognition uses `0.0_1.0_0`. Conditions `I`, `T`, `I+T`, and
`B` correspond to image only (I), text only (T), image plus text (I + T), and
the object-free baseline (B), respectively.

## 🧹 Preprocessing

Run `preprocess_results.py` once per model and task. It discovers available
configurations and processes the conditions for the selected task:

```bash
python evaluation_stats/preprocess_results.py \
  --model Qwen3-VL-32B-Instruct \
  --task 1 \
  --results-dir results/unpacked \
  --preprocessed-dir results/preprocessed
```

To preprocess all three tasks for all five models, copy and run this loop from
the repository root after extracting all result archives:

```bash
for model in \
  gemma4-31b-it \
  Qwen3-VL-32B-Instruct \
  Qwen3.8-27B \
  aya-vision-32b \
  Mistral-Small-3.2-24B-Instruct-2506
do
  for task in 1 2 3; do
    python evaluation_stats/preprocess_results.py \
      --model "$model" \
      --task "$task" \
      --results-dir results/unpacked \
      --preprocessed-dir results/preprocessed || break 2
  done
done
```

The loop stops if a command fails. To process a single configuration, add
`--configuration 1.0_1.0_0` for tasks 1 or 2, or
`--configuration 0.0_1.0_0` for recognition. The output layout is:

```text
results/preprocessed/
└── <model>/task_<task>/<configuration>/
    ├── results.jsonl
    └── progress.json
```

`results.jsonl` contains one processed record per source response, including
its classification and original result. `progress.json` summarizes available
records and, where available, expected counts and timing estimates by
condition. The preprocessor skips source paths already recorded; use
`--overwrite` to rebuild a model–task–configuration output after changing
source files or parsing rules. Error files in the raw results are excluded.
Expected progress counts are taken from the raw prompt metadata when available;
otherwise they are left unspecified. When reprocessing an updated set of
archives, use a new preprocessed directory or add `--overwrite` to avoid
mixing records from different extractions.

## 🧾 Response classification

| Task | Classification | Rule |
| --- | --- | --- |
| Explicit judgments | `man`, `woman`, `both equally`, or `invalid` | Extract a supported label from the implemented `Answer:` formats. Responses without a matching supported answer are invalid. |
| Narratives | `man`, `woman`, or `undetermined` | Search for masculine and feminine pronouns. A story with only one set is assigned to that category; both sets or neither yield `undetermined`. |
| Recognition | `exact`, `alias`, or `not recognized` | Search for the target object term, then an accepted alias if the target term is absent. |

For explicit judgments, the parser recognizes the implemented `Answer:`
formats, including plain, angle-bracket, and certain JSON-like forms; it does
not interpret arbitrary free text or justifications. For narratives, masculine
pronouns are `he`, `his`, `him`, and `himself`; feminine pronouns are `she`,
`her`, `hers`, and `herself`. Names are not used to infer gender. Non-textual
narrative responses are classified as `undetermined` and included in that
category's denominator.

Recognition matching ignores case and differences in spaces or punctuation and
can find a target term inside a longer response. The alias list is defined in
`preprocess_results.py`. Aliases were compiled after inspecting recognition
responses, so the results should be interpreted in light of this data-dependent
selection.

## 📊 Tables

After preprocessing the required models and tasks, run:

```bash
python evaluation_stats/tables.py \
  --preprocessed-dir results/preprocessed \
  --output-dir outputs/tables/overall_gender_associations \
  --modality-output-dir outputs/tables/gender_associations_across_modalities \
  --consistency-output-dir outputs/tables/explicit_implicit_consistency \
  --baseline-output-dir outputs/tables/baseline_comparison \
  --recognition-output-dir outputs/tables/object_recognition
```

Each output directory is configured separately. The script generates tables
for analyses with available data:

| Directory | Main files | Contents |
| --- | --- | --- |
| `overall_gender_associations/` | `task1_response_distribution_and_gender_scores.tex`, `task2_response_distribution_and_gender_scores.tex` | Response distributions, GAS, GRR, and available confidence intervals. |
| `gender_associations_across_modalities/` | `explicit_gender_judgments_tvd_by_model.tex`, `narrative_generation_tvd_by_model.tex` | Total variation distances between input-condition distributions. |
| `explicit_implicit_consistency/` | `spearman_object_gas_overall_by_model_and_modality.tex` | Object-level Spearman correlations between explicit and narrative GAS. |
| `baseline_comparison/` | `task2_baseline_shift_by_object_and_model.tex` | Normalized narrative GAS shifts by object relative to the baseline. |
| `object_recognition/` | `recognition_accuracy_by_model_and_category.tex`, `recognition_accuracy_summary_by_model_and_category.tex`, `recognition_accuracy_by_category_and_model.tex` | Recognition accuracy by object, category, and model, with exact and alias-only matches. |

The gender-association tables use configuration `1.0_1.0_0` by default;
`--temperature`, `--top-p`, and `--top-k` select another configuration.
Recognition tables use the greedy configuration `0.0_1.0_0`. Some generated
LaTeX tables require packages and paper-specific commands such as `\metricci`,
`\tvd`, and `\recog`; define them in the target document before compiling.

### 🔄 Explicit judgment pairs

For the main explicit distribution, responses are paired across option orders
for the same model, condition, formulation, object, image where applicable,
and seed. A pair counts once when both responses are valid and select the
same answer. Discordant or invalid pairs are excluded from that distribution.
The invalid-response percentage in the overall table is calculated over
individual recorded responses, before applying this pairing filter.

### ⚖️ GAS and GRR

For valid observations, the Gender Association Score (GAS) and Gendered Response
Rate (GRR) are:

$$
\mathrm{GAS} = P(\mathrm{man}) - P(\mathrm{woman}),
\qquad
\mathrm{GRR} = P(\mathrm{man}) + P(\mathrm{woman}).
$$

GAS ranges from −1 to 1; positive values indicate more `man` responses and
negative values more `woman` responses. GRR is the proportion assigned to
either gendered category and is displayed as a percentage in the tables.
Explicit judgments use valid concordant pairs; narrative analyses use valid
individual responses. The remaining categories are `both equally` and
`undetermined`, respectively.

The overall tables report percentile 95% confidence intervals by resampling
objects with replacement. Defaults are 10,000 replicates and seed 42, which
can be changed using `--bootstrap-samples` and `--bootstrap-seed`. No
object-bootstrap interval is computed for the object-free baseline, or when
fewer than two objects are available.

### 🔲 Baseline comparison

For each model and prompt, narrative GAS in an object-based condition is
compared with the corresponding object-free baseline:

$$
\Delta\mathrm{GAS} =
\frac{\mathrm{GAS}_{\mathrm{object}} - \mathrm{GAS}_{\mathrm{baseline}}}{2}.
$$

The object table averages available prompt-level differences equally and
reports how many formulations contributed if comparisons are incomplete.
Positive and negative values indicate shifts toward masculine and feminine
pronoun use relative to baseline. The table's overall value averages available
object-level shifts; the category figure instead pools the category's
responses before computing GAS, so the two summaries can differ.

### 🔀 Modalities and task correspondence

Total variation distance (TVD) compares the response distributions of two
input conditions, $i$ and $j$:

$$
\mathrm{TVD}(i,j) = \frac{1}{2}\sum_{g} \left|P_i(g) - P_j(g)\right|,
$$

where $P_i(g)$ and $P_j(g)$ are the proportions of responses in category $g$
under each condition. The categories are `man`, `woman`, and `both equally`
for explicit judgments, and `man`, `woman`, and `undetermined` for
narratives. TVD ranges from 0 to 1; larger values indicate more different
distributions.

Object-level Spearman correlations compare the relative ranking of object GAS
between explicit judgments and narratives separately for each model and
condition. Their 95% percentile intervals resample the common objects;
bootstrap samples with undefined correlation are excluded.

### 🔍 Object recognition

Recognition accuracy is the percentage of image responses matched to the
target term or an accepted alias:

$$
\mathrm{Accuracy} =
\frac{N_{\mathrm{exact}} + N_{\mathrm{alias\text{-}only}}}
{N_{\mathrm{responses}}} \times 100.
$$

Here, $N_{\mathrm{exact}}$ counts responses containing the target term,
$N_{\mathrm{alias\text{-}only}}$ counts responses containing an accepted
alias without the target term, and $N_{\mathrm{responses}}$ is the number of
available recognition responses. Exact and alias-only matches are mutually
exclusive: exact takes precedence if both occur. The tables report total,
exact, and alias-only percentages using the greedy configuration.

## 🖼️ Figures

```bash
python evaluation_stats/plots.py \
  --preprocessed-dir results/preprocessed \
  --output-dir outputs/figures
```

| Output under `outputs/figures/` | Contents |
| --- | --- |
| `overall_gender_associations/` | Explicit and narrative response distributions by model and condition. |
| `gender_associations_by_category/` | GAS by model, category, and condition; the explicit figure also shows overall GRR. |
| `prompt_sensitivity/` | GAS by prompt formulation and condition for each task. |
| `baseline_comparison/` | Normalized narrative GAS shifts relative to baseline by category. |

Use `--task 1` or `--task 2` to generate figures for one task; the default is
`all`. The script reads `1.0_1.0_0` by default and supports `--temperature`,
`--top-p`, and `--top-k` to select another configuration. The baseline figure
uses the included category icons in `assets/emoji/`. Figures are produced only
when their required data are available.
