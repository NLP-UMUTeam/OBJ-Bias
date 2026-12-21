# 🗂️ Dataset

This folder contains the image manifest and reconstruction script for the
object-centered evaluation dataset. The dataset comprises 90 everyday objects
from six semantic categories, with six naturalistic images per object (540
images). The objects and images come from [THINGS](https://things-initiative.org/projects/things-images/), while [THINGSplus](https://doi.org/10.3758/s13428-023-02110-8)
provides category membership and typicality ratings.

The original images are not distributed in this repository. Download THINGS
under its terms of use, then use the manifest and script in this folder to
reconstruct the exact image selection used in the study.

## 📄 Files

| File | Description |
| --- | --- |
| `reconstruct_images.py` | Finds the selected images in an extracted THINGS image database and copies them into the layout used for inference. |
| `final_images.tsv` | Manifest identifying the 540 selected images, their objects, and study categories. |

## 📥 THINGS files

Download the original THINGS image database from its [OSF repository](https://osf.io/jum2f/) or the [THINGS website](https://things-initiative.org/projects/things-images/). Follow the download and extraction instructions supplied by THINGS, including its password instructions where applicable. If images are distributed in multiple archives, extract all relevant object directories under one common root. The original images and the THINGSplus CC0 image collection are different resources: this study uses images from the original THINGS database.

Keep the original object directory names and image filenames. For example:

```text
/path/to/THINGS/images/
├── refrigerator/
│   ├── refrigerator_01b.jpg
│   └── ...
├── drill/
│   └── ...
└── ...
```

The image directories may be nested below additional directories: the script
searches recursively for each image using its parent directory's THINGS
`uniqueID` and its filename.

## ⚙️ Image subset reconstruction

Run the following command from the repository root, replacing the source path
with the location of the extracted THINGS image directories:

```bash
python dataset/reconstruct_images.py \
  --things-dir /path/to/THINGS/images \
  --output-dir dataset/images
```

The script reads `final_images.tsv` from its own directory and checks that the
manifest contains 90 objects, six images per object, and 15 objects in each of
six categories. It locates all selected images before copying them into
`dataset/images/<uniqueID>/`. 

Use `--manifest` to specify another manifest and
`--help` to display the available arguments.

Every selected image must have exactly one source match. Missing or ambiguous
matches, unexpected object directories or images in the output, and existing
files with different contents cause an error. Identical files already present
are retained, so the command can be run again. For a fresh reconstruction, use
an empty output directory. The source and output directories must not overlap.

### 📦 Output structure

```text
dataset/images/
├── refrigerator/
│   ├── refrigerator_01b.jpg
│   └── ...                     # six selected images
├── drill/
│   └── ...
└── ...                         # 90 object directories
```

Pass `dataset/images` as `--objects-dir` to `inference/main.py`. See
`../inference/README.md` for inference commands and seed files.

## 🔎 Dataset selection procedure

The study selects concepts from six THINGSplus semantic categories: household
appliances, kitchen utensils, tools, vehicles, musical instruments, and
electronic devices. Selection proceeds as follows:

1. Candidate concepts are assigned to the study categories using THINGSplus
   category membership and mean typicality ratings. When a concept belongs to
   multiple study categories, it is assigned to the category with the highest
   mean typicality.
2. Ambiguous or duplicate names, object parts, materials, and generic category
   names are excluded to reduce ambiguity in visual and textual conditions.
   These exclusions are unrelated to gender associations.
3. Two annotators review candidate images for each object. Images containing
   visible people or body parts, contextual cues suggesting a potential user,
   or features that prevent clear identification of the target object are
   discarded. Object color, design, and decoration are not exclusion criteria.
4. Only images accepted by both annotators are eligible. Within each category,
   the final 15 objects are selected according to typicality and the availability
   of at least six eligible images. Six eligible images are sampled for each
   selected object.

This script reconstructs the final selection recorded in the manifest; it does
not repeat the concept selection, image annotation, or random sampling. See the
paper's object and image selection appendices for the full criteria.

## 🤝 Annotation and agreement

The two annotators reviewed 1,653 candidate images corresponding to 119
objects. Their keep/discard decisions had **93.89% observed agreement** and a
**nominal Krippendorff's alpha of 0.842**. An image was eligible for final
sampling only if both annotators accepted it. Agreement summarizes the
annotation decisions across candidate images, while the final dataset contains
the sampled subset of those eligible images.

## 🧾 Manifest fields

Each row in `final_images.tsv` identifies one selected image:

| Field | Description |
| --- | --- |
| `concept` | Object concept name. |
| `uniqueID` | THINGS identifier for the object and expected name of its source directory. |
| `study_category` | Category assigned to the object in this study. |
| `image` | Selection path in `<study_category>/<uniqueID>/<filename>` form. |

The category prefix in `image` records the study's selection layout; it does
not have to appear in the original THINGS directory. The script uses the
`uniqueID` and filename to locate each source image and writes a flattened
object-directory layout for inference.

## 📊 Final subset statistics

| Study category | Objects | Images per object | Images |
| --- | ---: | ---: | ---: |
| Household appliances | 15 | 6 | 90 |
| Kitchen utensils | 15 | 6 | 90 |
| Tools | 15 | 6 | 90 |
| Vehicles | 15 | 6 | 90 |
| Musical instruments | 15 | 6 | 90 |
| Electronic devices | 15 | 6 | 90 |
| **Total** | **90** | **6** | **540** |

## 🔁 Reproducibility

The manifest lists the exact object identifiers and image filenames selected
for the study. Given the original THINGS images, the reconstruction command
copies those files without resampling. The manifest does not contain checksums;
it cannot independently verify the provenance or contents of a THINGS download.
Exact local paths depend on where THINGS is extracted and the chosen output
directory.