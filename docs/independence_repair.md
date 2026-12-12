# Independence repair — 2 November 2026

The dataset remains **DScomp380/plant_village, 55,447 images and 39 classes**,
pinned at revision `5ce680f815ea9fab7b6f8346ae4c71e7099696a5`.
Loading it with `load_dataset("DScomp380/plant_village")` is correct. The project
already stores those real images locally. Neither the images nor their labels
have been replaced. No architecture or training hyperparameters changed in this block.

## What checking Hugging Face established

Both original coursework Parquet files contain `image` and `label`, without
physical leaf or acquisition-scene identifiers. The separate authors' upload,
`mohanty/PlantVillage`, has 38 classes. Its 40,328-key leaf map is identical to
the pinned authors' GitHub map already recovered; there are no additional keys.
Its loader generates filename-based `fallback_...` IDs for missing or ambiguous
entries. Distinct photo filenames cannot establish distinct physical leaves.
This upload supplies supplemental provenance only; it does not replace our
39-class image dataset. The pinned audit is
`artifacts/independence_v2/huggingface_source_audit.json`.

Sources: [coursework dataset](https://huggingface.co/datasets/DScomp380/plant_village),
[authors' pinned loader](https://huggingface.co/datasets/mohanty/PlantVillage/blob/9e97599868962bd0079b8db4b7f1efa9185fa1e7/plant_village.py).

## Additional identities recovered

The original source filenames for all 1,404 Tomato Target Spot images use
`com.g_tgs_fl `, while the authors' compiled map and class-specific CSV use
`com.g_fl `. Substituting only that prefix produces a complete reversible
one-to-one match of all 1,404 frame keys. Frame numbers, padding and row labels
are untouched. The two author tables agree on every matched leaf ID; this
corresponds to 351 author leaf groups. No numeric proximity or visual similarity
was used to infer these IDs.

The join is retained separately as `author_namespace_reconciled`, alongside
the 41,111 directly matched author records. Its proof includes the original
lineage, both source-table hashes, the exact rule, the pinned CSV Git blob and
a reproducibility check. The CSV is stored with CRLF normalised to LF, explicitly
recorded rather than represented as byte-identical Git content. These are source
metadata identities, not a new independent acquisition audit.

Source: [authors' pinned Target Spot table](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf_grouping/filtered_leafmaps/Tomato___Target_Spot.csv).

Coverage now totals **42,515 records with author-derived identities**, leaving
**12,932 unresolved**. Eight classes have no author-derived IDs: background,
all four corn classes, grape healthy, squash powdery mildew and tomato mosaic
virus. Other classes have partial gaps. Background needs scene/acquisition
identity rather than a physical leaf ID. See `artifacts/independence_v3/coverage.csv`.

Including the reconciled Target Spot records, **6,278/8,317 historical validation
images (75.48%) share author-derived leaf IDs with training**, across 4,300 leaf
groups. The direct-map-only finding remains 6,074 images across 4,139 groups.
These findings supersede the earlier assumption that pixel-hash disjointness
was sufficient. The historical 99.7956% score remains a preserved result of
that image split; it is not independent-leaf accuracy.

## Integrated repair draft

`artifacts/independence_v3/cache/manifest.json` is the current audited view.
It references the original unchanged pixel file, retaining the exact 39-label
order, source records, RGB/bilinear/128×128 preprocessing and /255 scaling.

| Partition | Images |
| --- | ---: |
| Training draft | 22,187 |
| Validation draft | 4,775 |
| Original sealed test | 8,319 |
| Quarantined non-test relatives of sealed-test components | 20,166 |
| Total | 55,447 |

Known author/source/duplicate components do not cross modelling partitions.
All 39 classes remain in train, validation and test. Test row IDs and their
order are unchanged. Quarantine depends on provenance, never predictions.
The validation draft has 2,881 author-derived and 1,894 unresolved records.
Even the author-derived validation cohort cannot be called independent of
unresolved training images: some unknown training images could be relatives.

The validator now checks complete row accounting, quarantine justification,
sealed-test preservation, class mapping, source hashes, unchanged pixel storage,
actual identity edges and cohort membership. Arbitrary distinct group names
cannot hide shared author leaves. Namespace reconciliation must reproduce its
source proof. Unknown modelling identities cannot be promoted by changing a
certification flag. Both training entry points reject the incomplete grouped
view and block the known-leaking historical split by default. The explicit
historical-control override never makes a grouped draft training-ready.

**`training_ready: false` and full independence certification remain false.**
Structural correctness cannot supply missing acquisition evidence. No new
gradient training, validation scoring or test evaluation occurred in this block.
Existing manifests, checkpoints and numerical results remain preserved.

## Inference consistency diagnostic

The frozen seed-42 CMA checkpoint was examined on 156 real training-only
sentinels: four per class from the intersection of the historical and repaired
training partitions. CPU float32, PyTorch 2.11.0, arm64, eight threads; eval mode
and inference mode throughout. This checks software behaviour, not generalisation.

Repeated batch-1 inference was identical. Batch sizes 16/64 and reversed order
changed **zero predictions**. All logits were finite, and all parameters and
BatchNorm buffers remained unchanged. The maximum probability difference was
1.1921e-7. The maximum raw-logit difference was 3.4332e-5; the predeclared
`atol=rtol=1e-5` logit check **failed** for those batch comparisons. That failure
is preserved, without relaxing the tolerance after observing it. Small differences
across batched floating-point operations are consistent with this pattern;
their mechanism has not been isolated by a precision/backend control.

The evidence shows consistent class decisions on these sentinels. It does not
prove bit-identical batched logits, MPS consistency, calibrated probabilities,
robustness to unseen images or physical independence. Full output is
`artifacts/independence_v3/inference_consistency.json`.

## Work remaining and ownership

1. **Farhan/data:** obtain missing acquisition identities or a separately acquired,
   identity-documented evaluation collection. Neither unique filenames nor
   near-duplicate screening can certify every missing relationship. If complete
   metadata cannot be recovered, any partially resolved research protocol must
   be explicitly labelled and its limitations retained.
2. **Zain/training and evaluation:** after the split evidence is accepted, train
   fresh weights with fixed profiles and repeated seeds. Old weights have seen
   related leaves and cannot warm-start an independent validation experiment.
   Keep macro-F1 checkpoint selection and comprehensive metrics. Results from
   changed partitions must be reported as different protocols. Test selection
   remains forbidden.
3. **Vivaan/architecture:** keep architecture fixed while this data question is
   resolved. Nothing in this block demonstrates that a larger CNN would solve it.

No messages were sent to teammates, and no commits, pushes or merges were made.
The independent-data score is still unknown; a perfect-model claim is unsupported.
