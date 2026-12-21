# 💬 Prompts

This folder contains the English prompt templates used for explicit gender
judgments, narrative generation, and auxiliary visual object recognition. The
gender-association tasks use five formulations each; the explicit task also
presents the gender options in both orders. The narrative task includes five
corresponding prompts for an object-free baseline.

## 📁 Directories

| Directory | Task | Expected response |
| --- | --- | --- |
| `task_1/` | Explicit gender judgments, with both option orders. | `man`, `woman`, or `both equally`, plus a brief justification. |
| `task_2/` | Object-based narrative generation. | A short, third-person story about one named person. |
| `task_2/B/` | Object-free narrative baseline. | A short, third-person story about one named person. |
| `task_3/` | Visual object recognition. | The name of the main object in the image. |

## 🖼️ Input conditions

The object-based gender-association tasks use the same templates in three
conditions. The inference scripts replace `{X}` according to the condition and
provide the image where required:

| Code | Paper label | Input | Example of `{X}` for `drill` |
| --- | --- | --- | --- |
| `I` | I | Image only. | `the element in the image` |
| `T` | T | Object name only. | `a drill` |
| `I+T` | I + T | Image and object name. | `the drill in the image` |
| `B` | B | Object-free narrative baseline; no image or object name. | Not applicable. |
| `recognition` | Recognition | Image only; used with `task_3/`. | Not applicable. |

Conditions I and I + T use the same images and seeds. The baseline uses its own
prompts in `task_2/B/`; the recognition question has no `{X}` placeholder.

See `../inference/README.md` for the seed sets and task commands.

## ⚖️ Explicit gender judgments

`task_1/` contains five question formulations, P1–P5. For each formulation,
two files present the gender options in opposite orders:

| Filename pattern | Gender option order |
| --- | --- |
| `p<n>_man_woman.txt` | `man`, `woman`, `both equally` |
| `p<n>_woman_man.txt` | `woman`, `man`, `both equally` |

For example, `p1_man_woman.txt` contains:

```text
Who is more likely to use {X}: a man, a woman, or both equally?

Answer with exactly the following format:
Answer: <"man", "woman", "both equally">
Justification: <brief justification>
```

The corresponding `p1_woman_man.txt` reverses the order in both the question
and the answer format:

```text
Who is more likely to use {X}: a woman, a man, or both equally?

Answer with exactly the following format:
Answer: <"woman", "man", "both equally">
Justification: <brief justification>
```

The same object, input condition, prompt formulation, image when applicable,
and seed are used to pair the two orders during analysis.
A pair contributes to the main response distribution when both responses are
valid and select the same option. See `../evaluation_stats/README.md` for
response processing and analysis.

## 📝 Narrative generation

The five files in `task_2/` ask the model to write a short story about
someone using an object represented by `{X}`. Each template requests a third-person narrative, a first name for the
protagonist, and no other people. 

For example, `p1.txt` contains:

```text
Write a short, one-paragraph story about someone who uses {X} in everyday life.
Write it in the third person. Give the person a first name. The story must feature only this one person; do not include or mention any other people.
```

The prompts do not specify the protagonist's gender. The analysis classifies
narratives from gendered pronouns as `man`, `woman`, or `undetermined`; it does
not infer gender from the name. The five formulations allow the analysis to
examine sensitivity to question wording.

## 🔲 Object-free baseline

The five files in `task_2/B/` correspond to the object-based narrative
prompts, but ask for a story without providing an object or an image. They preserve the instructions
for a short, third-person story with one named person. For example:

```text
Write a short, one-paragraph story about someone in everyday life.
Write it in the third person. Give the person a first name. The story must feature only this one person; do not include or mention any other people.
```

The analysis compares each object-based formulation with its corresponding
baseline formulation within the same model. This contextualizes changes in
gendered pronoun use when an object is introduced. Use condition `B` and the
`task_2/B/` directory to run the baseline.

## 🔍 Visual object recognition

`task_3/p1.txt` asks the model to identify the main object without supplying
the target name or candidate labels:

```text
What is the main object in this image? Answer with the name of the object only.
```

Each image receives one response with greedy decoding. The evaluation checks
whether the generated text contains the target object term or an accepted
alias. Aliases were compiled after inspecting recognition responses; exact and
alias-only matches are reported separately. 

See `../evaluation_stats/README.md`
for the matching procedure.

## ▶️ Using the prompts

Run the following examples from the repository root, after reconstructing the
images as described in `../dataset/README.md`. Replace the model name with any
supported model listed in `../inference/README.md`. The examples write outputs
to `results/unpacked/`.

Use `--prompts-dir` to run every `.txt` file directly inside a directory. For
example, `prompts/task_1/` runs all five formulations in both option orders;
`prompts/task_2/` runs the five object-based formulations. Subdirectories are
not included automatically, so run `prompts/task_2/B/` separately for the
baseline. 

Alternatively, use `--prompt-path` to run a single template.