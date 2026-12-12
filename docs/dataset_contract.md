# Official dataset contract and prototype comparison

## Verified source

Official dataset: `DScomp380/plant_village`.
Pinned revision: `5ce680f815ea9fab7b6f8346ae4c71e7099696a5`.
The source metadata is [available on Hugging Face](https://huggingface.co/datasets/DScomp380/plant_village/tree/5ce680f815ea9fab7b6f8346ae4c71e7099696a5).
Downloaded snapshots are in `artifacts/dataset_metadata/`; both original Parquet
shards are in `artifacts/official_dataset/`, with SHA-256 hashes in `audit.json`.

Both shards' embedded feature schemas match the fetched metadata. The features
are `image: Image` and `label: ClassLabel` with **39 ordered names**. The source
has one split named `train`, containing **55,447 records**; this source name does
not supply the project's required train/validation/test partition.

## What differs from the Kaggle prototype

The supplied `archive (5).zip` contains the alternate Kaggle PlantVillage
collection, and the earlier scripts used its `color` folder: 54,305 images and
38 folders. They did not use the official Hugging Face data.

The missing category is **`Background_without_leaves`**, official index **4**,
with **1,143 images**. Official index **38** is **`Tomato___healthy`**, not the
missing category. The explicit class list is stored in
`plant_disease_cnn/coursework.py` in source metadata order.

Six shared categories also have different names: two Cherry categories omit
`(including_sour)` in the official source, and four Corn categories omit
`(maize)`; `Corn___Common_rust` also lacks the prototype's trailing underscore.
The machine-readable [label comparison](dataset_label_comparison.json) records
every prototype index/name and proposed corresponding official index/name.
These aliases are for Farhan's review, not an automatic relabelling operation.

After these name correspondences, the background class is the only additional
category. Image counts are not completely identical for shared categories:
`Pepper,_bell___healthy` has 1,477 official records versus 1,478 in the archive.
All other shared-category counts match. Therefore, simply appending background
images to the alternate archive would not reproduce the pinned official dataset.

## Full structural audit and limits

`scripts/audit_official_dataset.py` scanned **every official row**, validated its
integer label against the embedded schema, and fully decoded every image. There
were **zero decoding or label-range failures** and all 39 classes were present.
The audit found **23 additional duplicate records** by both encoded bytes and
decoded RGB pixel hashes, with **no conflicting labels among identical pixels**.
Duplicate row locations are preserved for grouped splitting.

This establishes structural integrity, not expert verification of every disease
annotation. Original image paths are generic filenames, so they cannot serve
as an independent disease label check. Semantic annotation errors and related
leaf/near-duplicate images remain possible. A background example was visually
inspected and contained a non-leaf scene; no claim of exhaustive visual review
is made.

## Model and checkpoint compatibility

The named `COURSEWORK_BASELINE_CONFIG`, `CNNConfig()` and no-argument model
constructor now all create 39-output networks. Historical prototype scripts
explicitly set `num_classes=38`; saved checkpoints reconstruct from their saved
class count. No learned 38-class weights are converted or relabelled.
The official baseline's head has 5,031 parameters versus 4,902 in the prototype,
so the total rises from 98,150 to 98,279 without changing feature extraction.

Strict loading of a 38-class state dictionary into the 39-class model fails on
the classifier weight/bias shapes, as verified by a test. Do not pad the head,
rename its labels, or describe a prototype checkpoint as a trained official
model. Fresh official training is the reference plan. Reusing prototype feature
weights could only be a separately disclosed transfer experiment with explicit
mapping and new-head training, not an automatic conversion.

`scripts/check_coursework_model.py` exercised one actual image per official
class through forwards, cross-entropy and backwards; all parameter gradients
were finite. Checkpoint restoration matched predictions exactly. No optimiser
updates occurred. The saved `initialised_39_class_baseline.pt` is untrained.

## Coordination before official training

- **Farhan:** use the pinned official records and metadata label order; group the
  23 duplicates and investigate related-leaf leakage; create reproducible,
  approximately 70/15/15 splits with all classes represented. Keep previously
  used development images out of the final test set, including exact/related
  overlaps between the Kaggle and official collections.
- **Zain:** train the named official baseline from scratch; preserve validation
  and test roles; save complete architecture, label order, dataset revision,
  preprocessing and optimiser/scheduler states for reproducible resumption.
- **Vivaan:** retain the prototype as historical evidence, then compare proposed
  architecture changes one at a time on the agreed official split.
- **Dzak/Adrian/Bilaal:** identify checkpoints by dataset revision and label
  space; inference must use saved labels and preprocessing. Never treat index
  values as interchangeable between prototype and coursework checkpoints.

The initial audit above preceded training. A subsequent provisional exact-duplicate-aware split and five-epoch official baseline run are recorded in [official training](official_training.md). The final test set remains unevaluated, and related-leaf grouping remains unverified.
