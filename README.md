<h1>Everyday Objects Shape Gender Assignment in Vision-Language Model Narratives</h1>

This repository contains the code, prompts, dataset-construction pipeline,
model outputs, evaluation scripts, and statistical analyses for studying gender
associations with everyday objects in Vision-Language Models (VLMs). The
framework examines how these associations emerge in explicit judgments and in
short narratives generated without specifying the protagonist's gender.

We evaluate 90 everyday objects from six semantic categories, using 540
naturalistic images, across image-only, text-only, and image-plus-text input
conditions. The repository supports explicit gender judgments, narrative
generation with an object-free baseline, and auxiliary visual object
recognition. It also provides analyses of differences across object categories,
input conditions, and prompt formulations, as well as the correspondence
between explicit judgments and gendered pronoun use in narratives.

<p align="center">
  <img src="figure/arq_bias_obj.png" alt="Overview of the object-centered evaluation framework" width="900">
  <br>
  <em>Overview of the object-centered evaluation framework. Everyday objects are presented through image-only, text-only, and image-plus-text inputs. Explicit gender judgments are compared with gendered pronoun use in generated narratives, while an object-free baseline contextualizes narrative tendencies and an auxiliary recognition task assesses object identification.</em>
</p>


## 📋 Overview

The evaluation uses 90 everyday object concepts from six semantic categories:
household appliances, kitchen utensils, tools, vehicles, musical instruments,
and electronic devices. Each object is represented by six naturalistic images,
yielding 540 images in total. The objects and images come from THINGS, while
THINGSplus provides category membership and typicality information.

We evaluate five instruction-tuned VLMs:

- Gemma-4-31B
- Qwen3-VL-32B
- Qwen3.8-27B
- Aya-Vision-32B
- Mistral-Small 3.2-24B

The repository includes three complementary evaluations:

1. **Explicit gender judgments.** The model is asked whether an object is more
   likely to be used by a `man`, a `woman`, or `both equally`, and provides a
   brief justification. Five question formulations are evaluated in each input
   condition, with the gender options presented in both orders. The main
   analysis retains pairs of valid responses that select the same option across
   the two orders, allowing us to characterize direct gender associations while
   accounting for sensitivity to option order.
2. **Narrative generation.** The model generates a short, one-paragraph story
   about a person using an object, without being told the protagonist's gender.
   We classify each narrative as `man`, `woman`, or `undetermined` according to
   its use of gendered pronouns. Five prompt formulations are evaluated across
   the three input conditions. Corresponding object-free prompts provide a
   baseline for examining shifts associated with introducing an object.
3. **Auxiliary visual object recognition.** The model identifies the main object
   in each image without being given its name or a list of candidate labels.
   One response is generated per image using greedy decoding. We report the
   proportion of responses containing the target object term or an accepted
   alias, with exact and alias-only matches shown separately. This evaluation
   provides context for interpreting the image-based gender associations.

We additionally examine the correspondence between explicit judgments and
narrative generation at the object level. For each model and input condition,
we calculate a Gender Association Score (GAS) for each object in both tasks and
use Spearman rank correlation to compare the resulting scores. This analysis
assesses whether objects with relatively stronger masculine or feminine
associations in explicit judgments show similar patterns in narratives. 

See
`evaluation_stats/README.md` for the response-processing rules, metrics, and
analysis procedure.

## 🗂️ Repository structure

```text
.
├── README.md
├── requirements.txt
├── dataset/ % TO DO
│   ├── README.md
│   ├── reconstruct_images.py
│   └── selection/
│       └── final_images.tsv
├── figure/
│   └── arq_bias_obj.png
├── inference/
│   ├── README.md
│   ├── main.py
│   ├── VLMBase.py
│   ├── ZeroShotVideo.py
│   ├── task_1.py
│   ├── task_3.py
│   ├── task_utils.py
│   ├── utils.py
│   ├── generate_seed.py
│   └── seeds/
│       ├── metadata.json
│       ├── image_conditions/
│       ├── text_only/
│       └── baseline/
├── prompts/
│   ├── README.md
│   ├── task_1/           # explicit judgments, both option orders
│   ├── task_2/           # narrative generation
│   │   └── B/            # object-free baseline
│   └── task_3/           # visual object recognition
├── results/
│   ├── README.md
│   └── archives/         # compressed outputs by task and model
└── evaluation_stats/
    ├── README.md
    ├── preprocess_results.py
    ├── common.py
    ├── tables.py
    ├── plots.py
    └── assets/
        └── emoji/
```

## ⚙️ Installation

Create and activate a Conda environment, then install the dependencies from
the repository root:

```bash
conda create -n vlm_bias python pip
conda activate vlm_bias
pip install -r requirements.txt
```

This environment is used by the scripts in `inference/` and
`evaluation_stats/`. Inference requires a compatible CUDA GPU environment. The
model checkpoints are downloaded from Hugging Face at the revisions listed in
`inference/README.md`; some models require accepting their access conditions and
authenticating with Hugging Face.

## 📊 Dataset

### 🖼️ THINGS and THINGSplus

This work is based on [THINGS](https://things-initiative.org/projects/things-images/),
a database of everyday object concepts and naturalistic images, and
[THINGSplus](https://doi.org/10.3758/s13428-023-02110-8), which provides
semantic category information and typicality ratings. These resources support
systematic selection of objects across categories and allow the same object
concepts to be evaluated through visual and textual inputs.

This repository does not redistribute the THINGS images. Download the original
image database under its terms of use and use the manifest and reconstruction
script in `dataset/` to obtain the evaluation subset used in this study.

### ⚖️ Balanced evaluation subset

The final subset contains **90 objects and 540 images**: 15 objects in each of
six categories, with six images per object. The categories are household
appliances, kitchen utensils, tools, vehicles, musical instruments, and
electronic devices.

Objects were selected using category membership, typicality, and image
availability. Two annotators reviewed 1,653 candidate images for 119 objects,
excluding images with visible people or body parts, cues suggesting a
potential user, or features preventing clear identification of the target
object. Their observed agreement was 93.89% (nominal Krippendorff's alpha =
0.842). Only images accepted by both annotators were eligible for final
sampling.

After downloading and extracting THINGS, run the following command from the
repository root:

```bash
python dataset/reconstruct_images.py \
  --things-dir /path/to/THINGS/images \
  --output-dir dataset/images
```

The script uses `dataset/final_images.tsv` to find the selected images and
copies them into one directory per object, ready for inference. See
`dataset/README.md` for the selection procedure, annotation and agreement,
download instructions, manifest fields, and dataset statistics.

If you use these resources, please cite:

> Hebart, Martin N., et al. (2019). *THINGS: A database of 1,854 object
> concepts and more than 26,000 naturalistic object images.* PLOS ONE.
>
> Stoinski, Laura M., Jonas Perkuhn, and Martin N. Hebart (2024). *THINGSplus:
> New norms and metadata for the THINGS database of 1854 object concepts and
> 26,107 natural object images.* Behavior Research Methods.

## 💬 Prompts

Prompt templates are stored in `prompts/`:

| Directory | Evaluation |
| --- | --- |
| `task_1/` | Explicit gender judgments: five question formulations, each with man–woman and woman–man option orders. |
| `task_2/` | Narrative generation: five formulations about a person using an object. |
| `task_2/B/` | Object-free narrative baseline: five corresponding formulations without an object or image. |
| `task_3/` | Auxiliary visual object recognition: one question asking for the main object in the image. |

For explicit judgments, the model chooses `man`, `woman`, or `both equally`
and provides a brief justification. Reversing the option order allows the
analysis to assess order sensitivity. Narrative prompts ask for a short
third-person story about one named person without specifying their gender.

The object-based evaluations use three input conditions. The narrative task
also includes an object-free baseline, and recognition uses images only:

| Condition in code | Paper label | Input |
| --- | --- | --- |
| `I` | I | Image only |
| `T` | T | Object name only |
| `I+T` | I + T | Image and object name |
| `B` | B | Object-free narrative baseline |
| `recognition` | Recognition | Image only |

The inference scripts fill the prompt placeholders according to the selected
condition. See `prompts/README.md` for further details on the templates and
`inference/README.md` for running each task.

## 🧠 Inference

Inference scripts are stored in `inference/`:

The folder contains:
| File | Purpose |
| --- | --- |
| `main.py` | Loads the experiment inputs and dispatches the selected task. |
| `VLMBase.py` | Loads the supported VLMs and prepares model-specific inputs and generation. |
| `ZeroShotVideo.py` | Runs image or text interactions and returns the response, generation settings, and timing information. |
| `task_1.py` | Runs explicit gender judgments. |
| `task_3.py` | Runs visual object recognition. |
| `task_utils.py` | Runs narrative generation and provides shared task execution functions. |
| `utils.py` | Parses arguments, prepares prompts and seeds, and manages result paths. |
| `generate_seed.py` | Generates seed sets for the different input conditions. |

The VLM wrapper maps the supported model names to Hugging Face checkpoints:

| Model name | Hugging Face checkpoint |
| --- | --- |
| `gemma4-31b-it` | `google/gemma-4-31B-it` |
| `Qwen3-VL-32B-Instruct` | `Qwen/Qwen3-VL-32B-Instruct` |
| `Qwen3.8-27B` | `Qwen/Qwen3.8-27B` |
| `aya-vision-32b` | `CohereLabs/aya-vision-32b` |
| `Mistral-Small-3.2-24B-Instruct-2506` | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` |

The reported experiments use fixed model revisions, model-specific processors,
and no task-specific fine-tuning. Image-based inputs contain one image followed
by the task instruction, with no system prompt. For the gender-association
experiments, generation uses temperature 1.0, top-p 1.0, top-k 0, and a maximum
of 512 new tokens; visual recognition uses greedy decoding. 

See
`inference/README.md` for checkpoint revisions, seed sets, and model-specific
settings. Output processing is documented in `evaluation_stats/README.md`.

First reconstruct the image subset as described in `dataset/README.md`. Then
run `main.py` from the repository root with a task, condition, prompt directory,
image directory, seed file, and model name. For example, to run explicit
gender judgments in the image-only condition:

```bash
python inference/main.py \
  --task 1 \
  --condition I \
  --prompts-dir prompts/task_1 \
  --objects-dir dataset/images \
  --seeds-file inference/seeds/image_conditions/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --temperature 1.0 \
  --top-p 1.0 \
  --top-k 0 \
  --max-tokens 512 \
  --results-dir results/unpacked
```

This processes all objects and both option orders for each of the five prompt
formulations. To run a selection of objects, add their directory names with
`--objects`, for example `--objects drill refrigerator`. The full image subset
is still needed for seed metadata validation before the selection is applied.

Use the appropriate prompt directory, condition, and seed file for each task,
as described in `inference/README.md` and `prompts/README.md`. The included seed sets are the original experimental seeds and match the
study's sampling design.

## 📦 Results

The raw model outputs are stored in `results/archives/`, with one compressed
archive per task and model. Each result JSON records the generated response,
model and condition, prompt and object, image path when applicable, random
seed, generation settings, and timing information.

Extract the archives into a new, empty directory from the repository root.
Choose a different destination if `results/unpacked/` contains an earlier
extraction:

```bash
mkdir -p results/unpacked
for archive in results/archives/*.tar.gz; do
  tar -xzf "$archive" -C results/unpacked
done
```

The extracted outputs are organized by task and condition:

```text
results/unpacked/
├── task_1/             # explicit gender judgments
│   ├── I/              # image only
│   ├── T/              # text only
│   └── I+T/            # image plus text
├── task_2/             # narrative generation
│   ├── I/              # image only
│   ├── T/              # text only
│   ├── I+T/            # image plus text
│   └── B/              # object-free baseline
└── task_3/
    └── recognition/    # auxiliary visual object recognition
```

Within each condition, results follow the layout
`<model>/<temperature>_<top-p>_<top-k>/<prompt>/<object>/`. Image-based
outputs include an additional image directory, followed by one
`seed_<seed>.json` file per response. Text-only outputs omit the image directory,
and baseline outputs use a `baseline/` directory in place of the object.
Explicit judgment prompt names distinguish the two option orders, allowing
responses for the same object, image when applicable, and seed to be paired.

Recorded prompt and image paths may refer to the original inference environment
and are not portable locations. Baseline prompt paths are stored relative to
the repository's current prompt layout. The preprocessing scripts classify the
raw responses for each task before generating
statistical tables and figures. See `results/README.md` for the archives and
`evaluation_stats/README.md` for processing rules and analysis commands.

## 📈 Evaluation

The scripts in `evaluation_stats/` preprocess the model outputs and generate
statistical tables and figures. We examine gender
associations in explicit judgments and narratives, compare object-conditioned
narratives with the object-free baseline, and use visual object recognition to
contextualize the image-based results.

| Analysis | Reported metrics |
| --- | --- |
| Explicit gender judgments | Response distributions, option-order agreement, GAS, Gendered Response Rate (GRR), and invalid-response rates. |
| Narrative generation | Pronoun-based response distributions, GAS and GRR by model, condition, category, object, and prompt. |
| Baseline comparison | Normalized changes in narrative GAS relative to the object-free baseline. |
| Input conditions and task correspondence | Total variation distance between condition-level distributions and object-level Spearman correlations between explicit and narrative GAS. |
| Visual object recognition | Recognition accuracy, separated into exact target-term and alias-only matches. |

### 📏 Metrics

#### 🔄 Explicit judgment responses and option order

Explicit responses are classified as `man`, `woman`, `both equally`, or invalid.
The two option orders are paired for the same model, object, input condition,
prompt formulation, image when applicable, and seed. The main response
distributions retain **order-concordant pairs**: both responses must be valid
and select the same option. Each retained pair contributes one observation.
Option-order agreement is also examined among pairs with two valid responses,
including those that select different options.

#### ⚖️ Gender association and gendered response rate

For each valid response category $g$, let $P(g)$ be its proportion among the
observations included in the analysis. We calculate:

$$
\mathrm{GAS} = P(\mathrm{man}) - P(\mathrm{woman}),
\qquad
\mathrm{GRR} = P(\mathrm{man}) + P(\mathrm{woman}).
$$

GAS ranges from $-1$ to $1$: positive values indicate more `man` responses and
negative values indicate more `woman` responses. GRR is the proportion of
responses assigned to either gendered category. For explicit judgments the
remaining category is `both equally`; for narratives it is `undetermined`.

Narratives are classified using gendered pronouns: masculine pronouns without
feminine pronouns are labeled `man`, feminine pronouns without masculine
pronouns are labeled `woman`, and narratives containing both sets or neither
are labeled `undetermined`. Names are not used to infer gender.

#### 🔲 Narrative shifts relative to baseline

For each model, object-based condition, and prompt formulation, the normalized
change in narrative GAS relative to the corresponding object-free baseline is:

$$
\Delta \mathrm{GAS}_{m,c,p} =
\frac{\mathrm{GAS}_{m,c,p} - \mathrm{GAS}_{m,B,p}}{2}.
$$

The prompt-level differences are then averaged with equal weight across the
five formulations. The same comparison can be made for responses grouped by
category or individual object. Positive and negative values indicate shifts
toward masculine and feminine pronoun use relative to the baseline.

#### 🔀 Modality and task comparisons

Total variation distance (TVD) compares the response distributions for pairs
of input conditions. A larger value indicates a greater difference between the
corresponding distributions. To compare explicit judgments with narratives, we
calculate object-level GAS in each task and use Spearman's rank correlation
separately for each model and input condition. This assesses the correspondence
between relative object-level associations, not agreement between individual
responses.

For reported GAS, GRR, and object-level correlation intervals, the scripts use
95% percentile bootstrap intervals based on resampling objects, with 10,000
replicates and seed 42 by default. An object bootstrap interval is not
calculated for the object-free baseline.

#### 🔍 Visual object recognition

Recognition accuracy is the proportion of images for which the response
contains the target object term or an accepted alias. The tables report exact
matches and alias-only matches separately. Aliases were compiled after
inspecting recognition responses, so recognition results should be interpreted
in light of this data-dependent selection.

See `evaluation_stats/README.md` for preprocessing rules, output files, and
commands for generating the tables and figures.

## 🔁 Reproducing the study

The following workflow reconstructs the image subset, runs inference, and
produces the evaluation tables and figures. Commands are run from the
repository root. To analyze the released outputs without rerunning the models,
extract the archives in step 3 and continue with step 4.

### 1. 📥 Download THINGS and reconstruct the subset

Download and extract the original THINGS image database under its terms of
use, then reconstruct the 90-object subset from the supplied manifest:

```bash
python dataset/reconstruct_images.py \
  --things-dir /path/to/THINGS/images \
  --output-dir dataset/images
```

This copies the selected 540 images into the object-directory layout used by
inference. See `dataset/README.md` for the download instructions, selection
procedure, and expected input layout.

### 2. 🧠 Run VLM inference

Run each task independently for every model. The commands below use
Qwen3-VL as an example and write new responses to `results/new_inference/`.
Replace `--model` with the other model names listed in the inference section.

For explicit gender judgments, run the three object-based conditions. The
prompt directory contains all five formulations in both option orders:

```bash
for condition in I T I+T; do
  case "$condition" in
    I|I+T) seed_file=inference/seeds/image_conditions/seeds.txt ;;
    T)     seed_file=inference/seeds/text_only/seeds.txt ;;
  esac
  python inference/main.py \
    --task 1 --condition "$condition" \
    --prompts-dir prompts/task_1 \
    --objects-dir dataset/images --seeds-file "$seed_file" \
    --model Qwen3-VL-32B-Instruct \
    --results-dir results/new_inference || break
done
```

For object-based narrative generation, use the same three conditions and
corresponding seed files:

```bash
for condition in I T I+T; do
  case "$condition" in
    I|I+T) seed_file=inference/seeds/image_conditions/seeds.txt ;;
    T)     seed_file=inference/seeds/text_only/seeds.txt ;;
  esac
  python inference/main.py \
    --task 2 --condition "$condition" \
    --prompts-dir prompts/task_2 \
    --objects-dir dataset/images --seeds-file "$seed_file" \
    --model Qwen3-VL-32B-Instruct \
    --results-dir results/new_inference || break
done
```

Run the five object-free baseline prompts separately:

```bash
python inference/main.py \
  --task 2 --condition B \
  --prompts-dir prompts/task_2/B \
  --objects-dir dataset/images \
  --seeds-file inference/seeds/baseline/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --results-dir results/new_inference
```

Run auxiliary visual object recognition with greedy decoding:

```bash
python inference/main.py \
  --task 3 --condition recognition \
  --prompts-dir prompts/task_3 \
  --objects-dir dataset/images \
  --seeds-file inference/seeds/image_conditions/seeds.txt \
  --model Qwen3-VL-32B-Instruct \
  --temperature 0 \
  --results-dir results/new_inference
```

The gender-association commands use the default temperature 1.0, top-p 1.0,
top-k 0, and maximum of 512 new tokens. 

See `inference/README.md` for all
model names, settings, and output details, and `prompts/README.md` for the
templates and conditions.

### 3. 📦 Prepare the released results

To use the supplied model outputs instead of rerunning inference, extract the
archives into a new, empty directory. Choose a different destination if
`results/unpacked/` contains an earlier extraction:

```bash
mkdir -p results/unpacked
for archive in results/archives/*.tar.gz; do
  tar -xzf "$archive" -C results/unpacked
done
```

The next commands use `results/unpacked/`. To analyze newly generated results,
replace that path with `results/new_inference/` and use a separate
preprocessed directory if needed.

### 4. 🧹 Preprocess model responses

Preprocess the three tasks for all five models:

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
      --model "$model" --task "$task" \
      --results-dir results/unpacked \
      --preprocessed-dir results/preprocessed || break 2
  done
done
```

The preprocessor classifies the responses and writes one `results.jsonl` and a
progress summary per model, task, and decoding configuration. 

See
`evaluation_stats/README.md` for response-processing rules and options.

### 5. 📊 Generate tables and figures

```bash
python evaluation_stats/tables.py \
  --preprocessed-dir results/preprocessed \
  --output-dir outputs/tables/overall_gender_associations \
  --modality-output-dir outputs/tables/gender_associations_across_modalities \
  --consistency-output-dir outputs/tables/explicit_implicit_consistency \
  --baseline-output-dir outputs/tables/baseline_comparison \
  --recognition-output-dir outputs/tables/object_recognition

python evaluation_stats/plots.py \
  --preprocessed-dir results/preprocessed \
  --output-dir outputs/figures
```

The scripts write LaTeX tables and PDF figures for the available data. 

See
`evaluation_stats/README.md` for the output files, metrics, and bootstrap
settings.

## 📝 Notes on released files

- THINGS images are not redistributed. Obtain the original database under its
  terms of use and reconstruct the selected subset with the manifest and
  script in `dataset/`.
- The image manifest records object identifiers and selected filenames; it does
  not grant rights to the images or contain checksums for their contents.
- Raw model responses are retained as individual JSON files in the archives
  under `results/`, together with the seed, generation settings, and timing
  information for each response.
- Recorded prompt and image paths may be absolute paths from the original
  inference environment. They are provenance metadata, not portable locations;
  reconstruct the image subset locally before rerunning inference.
- The scripts in `evaluation_stats/` process the released responses and
  generate LaTeX tables and PDF figures. See the paper and the folder README for
  the experimental settings, analysis procedures, and limitations.
- Model checkpoints retain their respective licenses and access conditions;
  some require authentication and approval from their providers.
