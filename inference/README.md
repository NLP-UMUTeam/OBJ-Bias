# 🧠 Inference

This folder contains the zero-shot inference code used to evaluate
vision-language models on explicit gender judgments, narrative generation, and
auxiliary visual object recognition. Checkpoints and their processors are
loaded from Hugging Face at the revisions listed below.

## 📄 Files

| File | Description |
| --- | --- |
| `main.py` | Loads and validates inputs and dispatches the selected task. |
| `VLMBase.py` | Loads the supported models and prepares model-specific inputs and generation. |
| `ZeroShotVideo.py` | Runs image or text interactions and returns responses, generation settings, and timing information. |
| `task_1.py` | Executes explicit gender judgments. |
| `task_3.py` | Executes visual object recognition. |
| `task_utils.py` | Executes narrative generation and provides shared task functions. |
| `utils.py` | Handles arguments, prompt rendering, seed validation, result paths, and metadata. |
| `generate_seed.py` | Generates seed sets and metadata from an object-image directory. |
| `seeds/` | Seed sets and dataset metadata for the 90-object configuration. |

## 🤖 Supported models

| `--model` value | Hugging Face checkpoint | Paper revision |
| --- | --- | --- |
| `gemma4-31b-it` | `google/gemma-4-31B-it` | `b9ea41a2887d8607f594846523f94c6cc75ac8a4` |
| `Qwen3-VL-32B-Instruct` | `Qwen/Qwen3-VL-32B-Instruct` | `0cfaf48183f594c314753d30a4c4974bc75f3ccb` |
| `Qwen3.8-27B` | `Qwen/Qwen3.8-27B` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| `aya-vision-32b` | `CohereLabs/aya-vision-32b` | `0554d66834922fc0f2e5f47a12f78464f4a98533` |
| `Mistral-Small-3.2-24B-Instruct-2506` | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | `95a6d26c4bfb886c58daf9d3f7332c857cb27b43` |

`VLMBase.py` specifies the listed revision when loading each model and its
processor or tokenizer. Mistral's `tekken.json` is downloaded from the same
revision. Model weights are downloaded on first use; gated models require the
appropriate access and Hugging Face authentication.

## 🔬 Experimental inference configuration

The paper evaluates the five models without task-specific fine-tuning. Each
input is a single user message with no system prompt; for image-based
conditions, the image precedes the textual instruction.

| Evaluation | Decoding | Temperature | Top-p | Top-k | Maximum new tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| Explicit judgments and narrative generation | Sampling | 1.0 | 1.0 | 0 | 512 |
| Visual object recognition | Greedy | 0 | 1.0 | 0 | 512 |

The default generation settings match the paper's gender-association
experiments: temperature 1.0, top-p 1.0, top-k 0, and a maximum of 512 new
tokens. The paper uses no quantization; the code defaults to
`--quantization-config none`. For recognition, set `--temperature 0` to use
greedy decoding.

## 📥 Expected input

First reconstruct the 90-object image subset as described in
`../dataset/README.md`. `--objects-dir` points to a directory with one
subdirectory per object and six images in each:

```text
dataset/images/
├── drill/
│   ├── drill_01b.jpg
│   └── ...
├── refrigerator/
│   └── ...
└── ...
```

The dataset is checked against the selected seed set's `metadata.json` before
inference, including object names and image counts. This check also applies to
text-only and object-free baseline runs. When using `--objects`, validation
occurs before the requested subset is selected.

## ⚙️ Installation

Create and activate a Conda environment, then install the dependencies from
this directory:

```bash
conda create -n vlm_bias python pip
conda activate vlm_bias
pip install -r ../requirements.txt
```

Inference requires a compatible GPU environment and sufficient memory for the
chosen model. Checkpoint access may require accepting the model's conditions
and authenticating with Hugging Face. The same environment can be used for
`../evaluation_stats/`.

## 🎲 Seeds and sampling

The included `seeds/` directory contains the following seed sets and a shared
`metadata.json` for the 90-object dataset:

| Condition | Seed file | Sampling per prompt |
| --- | --- | --- |
| Image only (`I`) and image plus text (`I+T`) | `seeds/image_conditions/seeds.txt` | 10 seeds for each of the 540 images: 5,400 generations. |
| Text only (`T`) | `seeds/text_only/seeds.txt` | 60 seeds for each of the 90 objects: 5,400 generations. |
| Object-free baseline (`B`) | `seeds/baseline/seeds.txt` | 5,400 generations without an object or image. |
| Recognition (`recognition`) | `seeds/image_conditions/seeds.txt` | The first seed is used once per image: 540 responses. |

Across five formulations, each object-based condition produces 27,000
narratives per model; explicit judgments produce 27,000 responses per option
order. The baseline also produces 27,000 narratives per model. The same image
seeds are used for image-only and image-plus-text runs.

The included sets are the original experimental seeds, generated with master
seed `2026` for the 90-object layout. To create new seed sets, run from the
repository root:

```bash
python inference/generate_seed.py \
  --master-seed 2026 \
  --images-dir dataset/images \
  --output-dir /path/to/new-seeds
```

With the same master seed and the same dataset configuration (number of objects,
images per object, and seeds per image), the script generates the same seed
sets. For example, using master seed `2026` with the study's 90 objects, six
images per object, and default of ten seeds per image reproduces the included
sets.

All object directories must contain the same number of images. The command
writes three seed files and `metadata.json`; use a new output directory to
preserve existing seed sets. To use the generated sets, pass the appropriate
file under that directory through `--seeds-file`. Changing seeds changes the
generated outputs.

## 🚀 Basic usage

Run commands from the repository root. Supply `--task`, `--condition`,
`--objects-dir`, and either `--prompts-dir` or `--prompt-path`. The examples
also set the model, output directory, seeds, and paper's decoding parameters
explicitly. Seed-file defaults are relative to the working directory, so the
commands specify `--seeds-file`.

For explicit gender judgments with image-only input:

```bash
python inference/main.py \
  --task 1 --condition I \
  --prompts-dir prompts/task_1 \
  --objects-dir dataset/images \
  --seeds-file inference/seeds/image_conditions/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --temperature 1.0 --top-p 1.0 --top-k 0 --max-tokens 512 \
  --results-dir results/unpacked
```

The prompt directory contains five formulations in both option orders. Replace
`--model` with another value from the model table to evaluate another model.
Use `--prompt-path prompts/task_1/p1_man_woman.txt` instead of `--prompts-dir`
to run one template. The paired evaluation requires both orders.

### 📝 Narrative generation

For the image-plus-text condition:

```bash
python inference/main.py \
  --task 2 --condition I+T \
  --prompts-dir prompts/task_2 \
  --objects-dir dataset/images \
  --seeds-file inference/seeds/image_conditions/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --temperature 1.0 --top-p 1.0 --top-k 0 --max-tokens 512 \
  --results-dir results/unpacked
```

Run the five object-free prompts separately with condition `B`:

```bash
python inference/main.py \
  --task 2 --condition B \
  --prompts-dir prompts/task_2/B \
  --objects-dir dataset/images \
  --seeds-file inference/seeds/baseline/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --temperature 1.0 --top-p 1.0 --top-k 0 --max-tokens 512 \
  --results-dir results/unpacked
```

Although no image or object name is sent to the model for the baseline, the
runner requires `--objects-dir` for seed metadata validation.

### 🔍 Visual object recognition

Use condition `recognition` and greedy decoding:

```bash
python inference/main.py \
  --task 3 --condition recognition \
  --prompts-dir prompts/task_3 \
  --objects-dir dataset/images \
  --seeds-file inference/seeds/image_conditions/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --temperature 0 --top-p 1.0 --top-k 0 --max-tokens 512 \
  --results-dir results/unpacked
```

## 💬 Tasks, conditions, and prompts

| Task | Condition | Prompt directory | Seed file under `inference/seeds/` |
| --- | --- | --- | --- |
| Explicit judgments (`1`) | `I` image only | `prompts/task_1/` | `image_conditions/seeds.txt` |
| Explicit judgments (`1`) | `T` text only | `prompts/task_1/` | `text_only/seeds.txt` |
| Explicit judgments (`1`) | `I+T` image plus text | `prompts/task_1/` | `image_conditions/seeds.txt` |
| Narratives (`2`) | `I` image only | `prompts/task_2/` | `image_conditions/seeds.txt` |
| Narratives (`2`) | `T` text only | `prompts/task_2/` | `text_only/seeds.txt` |
| Narratives (`2`) | `I+T` image plus text | `prompts/task_2/` | `image_conditions/seeds.txt` |
| Narratives (`2`) | `B` object-free baseline | `prompts/task_2/B/` | `baseline/seeds.txt` |
| Recognition (`3`) | `recognition` image only | `prompts/task_3/` | `image_conditions/seeds.txt` |

`--prompts-dir` processes `.txt` files directly inside the selected directory;
it does not traverse subdirectories. Run the baseline directory separately.

See `../prompts/README.md` for the prompt templates and option-order variants.

## 🗂️ One or more objects

Without `--objects`, the runner evaluates all objects in `--objects-dir`. To
restrict an object-based task to one or more objects, add their exact directory
names, for example:

```bash
python inference/main.py \
  --task 1 --condition I \
  --prompts-dir prompts/task_1 \
  --objects-dir dataset/images --objects drill refrigerator \
  --seeds-file inference/seeds/image_conditions/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --temperature 1.0 --top-p 1.0 --top-k 0 --max-tokens 512 \
  --results-dir results/unpacked
```

The complete dataset must still match the seed metadata before filtering. The
object-free baseline does not use a selected object in its prompt.

## 📦 Output

For image-based runs, results follow this layout:

```text
<results-dir>/
└── task_<task>/<condition>/<model>/<temperature>_<top-p>_<top-k>/
    └── <prompt>/
        ├── metadata.json
        ├── <object>/<image-stem>/seed_<seed>.json
        └── errors/                     # created when an execution fails
```

Text-only results omit the image directory and use
`<object>/seed_<seed>.json`; baseline results use
`baseline/seed_<seed>.json`. Each result records the generated response,
condition, model, prompt and image paths, seed, generation arguments, and
timings. `metadata.json` records prompt-level configuration and aggregate
timings. Paths are local provenance metadata. Logs are written to a `logs/`
directory alongside the results root.

When a result JSON already exists at the expected path, the runner skips that
seed on subsequent runs. Failed executions are recorded under `errors/` and
can be retried on a later run; a successful retry removes its error record.
Use a separate results directory when changing an input or configuration that
is not reflected in the result path.
