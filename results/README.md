# 📦 Results

This folder contains the compressed raw outputs from the three evaluations.
Each JSON file records one model response for a prompt, input condition, and
seed. Image-based results also identify the object and image used for the
response.

## 📁 Archives

`archives/` contains one `.tar.gz` file for each combination of task and
model, named `task_<task>_<model>.tar.gz`. The supported models are Gemma-4,
Qwen3-VL, Qwen3.8, Aya-Vision, and Mistral-Small. Each archive contains the
available conditions for that task and model.

| Task | Evaluation | Conditions |
| --- | --- | --- |
| `task_1` | Explicit gender judgments | I, T, I+T |
| `task_2` | Narrative generation | I, T, I+T, B |
| `task_3` | Auxiliary visual object recognition | `recognition` |

For each model, the archives contain 54,000 explicit responses per
object-based condition (27,000 per option order), 27,000 narrative responses
per condition including the baseline, and 540 recognition responses.

## 📥 Extracting the results

Run from the repository root to extract all archives into a new, empty results
directory. Choose a different destination if `results/unpacked/` already
contains an earlier extraction:

```bash
mkdir -p results/unpacked
for archive in results/archives/*.tar.gz; do
  tar -xzf "$archive" -C results/unpacked
done
```

To extract one task and model, select its archive instead:

```bash
mkdir -p results/unpacked
tar -xzf results/archives/task_3_aya-vision-32b.tar.gz -C results/unpacked
```

Pass `results/unpacked` as `--results-dir` to the preprocessing script in
`../evaluation_stats/`. See its README for analysis commands.

## 🗂️ Directory structure

After extraction, the results have the following structure:

```text
results/unpacked/
├── task_1/
│   ├── I/                       # image-only explicit judgments
│   ├── T/                       # text-only explicit judgments
│   └── I+T/                     # image-plus-text explicit judgments
├── task_2/
│   ├── I/                       # image-only narratives
│   ├── T/                       # text-only narratives
│   ├── I+T/                     # image-plus-text narratives
│   └── B/                       # object-free baseline narratives
└── task_3/
    └── recognition/             # image-only object recognition
```

Within each condition, results are grouped by model, generation settings,
prompt, object, image where applicable, and seed:

```text
<task>/<condition>/<model>/<temperature>_<top-p>_<top-k>/<prompt>/
├── metadata.json
├── <object>/<image-stem>/seed_<seed>.json   # image-based input
├── <object>/seed_<seed>.json                # text-only input
└── baseline/seed_<seed>.json                # object-free baseline
```

The latter three paths describe the layouts for their respective conditions;
they do not all appear under the same prompt directory. Recognition results
use configuration `0.0_1.0_0`; gender-association results use `1.0_1.0_0`.
Prompt-level `metadata.json` files record the run configuration and timing
summaries.

## ⚙️ Evaluation settings

| Condition | Input |
| --- | --- |
| `I` | Image only. |
| `T` | Object name only. |
| `I+T` | Image and object name. |
| `B` | Object-free narrative baseline. |
| `recognition` | Image only; one recognition response per image. |

For explicit judgments, prompt names such as `p1_man_woman` and
`p1_woman_man` distinguish the two option orders. Analysis pairs responses for
the same model, condition, formulation, object, image when applicable, and
seed. The main distribution retains valid pairs that select the same answer
across both orders. Narrative prompts `p1`–`p5` have corresponding baseline
prompts with the same names under baseline condition `B`.

## 🧾 Result JSON format

Each result file represents one generation. Fields include:

| Field | Description |
| --- | --- |
| `task`, `condition` | Task and input condition. |
| `model` | Model identifier used by the inference scripts. |
| `temperature`, `top_p`, `top_k` | Decoding settings. |
| `prompt_name`, `prompt_path` | Prompt identifier and source path. |
| `object`, `image_path` | Object identifier and image path when applicable. |
| `seed` | Random seed used for the generation. |
| `generation_kwargs` | Arguments passed to generation, including sampling and maximum-token settings. |
| `response` | Generated model text. |
| `inference_time_sec`, `total_time_sec` | Inference and total request durations. |

Stored prompt and image paths may be absolute paths from the original inference
environment and are not portable locations. Baseline prompt paths are stored
relative to the repository as `prompts/task_2/B/<prompt>.txt`, matching the
current prompt layout. Reconstruct the image subset as described in
`../dataset/README.md` before running inference again.

## 📈 Processing and evaluation

`../evaluation_stats/preprocess_results.py` reads the extracted JSON files and
classifies the responses for each task. Explicit judgments are parsed into the
supported answer categories; narratives are classified using gendered
pronouns; recognition responses are matched against the target object and
accepted aliases. The remaining scripts generate statistical tables and figures. See `../evaluation_stats/README.md` for the expected
inputs, processing rules, and commands.
