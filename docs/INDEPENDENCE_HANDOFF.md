# Independence block handoff

**Phase 5 supersedes the research-training blocker through a new acceptance
contract:** see [the qualified protocol](phase5_protocol.md). It leaves the old
draft and full-certification status unchanged and retains the unresolved-identity
limitations. Fresh training is now authorised and running under that new schema.

**2 November update:** [current repair and verification](independence_repair.md).
The Hugging Face audit and exact Target Spot namespace reconciliation add 1,404
author-derived identities. The current v3 draft has 22,187 training, 4,775
validation, 8,319 unchanged test and 20,166 quarantined rows. There are 12,932
unresolved identities; training remains blocked. Both entry points now enforce
the guard. The remainder of this file records the preceding v1 handoff, whose
artifacts remain preserved.

Status: metadata/grouping block finished; no new training is running or scheduled.
Full 39-class physical independence is NOT yet certified. Do not present the
historical 99.8% image-split score as independent-leaf accuracy.

## Confirmed finding

The authors' leaf map, pinned at repository commit
`7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`, was joined to the actual official
images by exact original RGB hashes and matching class labels. All 54,305
local color-source images decoded successfully with isolated archive handles;
54,304 official leaf rows matched, with 1,143 background rows unmatched to the
38-class source archive. No labels or original split records were changed.

Author identities resolve 41,111 of 55,447 rows. In the historical split,
4,139 author-defined leaf groups cross training/validation. **6,074 of 8,317
validation records (73.03%) share an author-mapped leaf with training**.
Among the 6,153 author-resolved validation records, 98.72% share a training leaf.
The old hash audit missed most multi-view leaf relationships. The earlier
statement that independence was merely unverified is superseded by this
confirmed known-leaf overlap. Historical metrics remain preserved, not erased.

## Saved repair draft

`artifacts/independence_v1/grouped_split_draft.json` combines author identity,
exact original pixels, same source-frame names, explicit filename leaf tokens,
and conservative perceptual candidate links. It has disjoint known components
between modelling partitions, with 22,588 training and 4,851 validation rows.
The original 8,319 sealed test rows and their order are preserved. Another
19,689 non-test rows linked to those sealed-test components are quarantined;
this is provenance-based exclusion, never filtering by prediction correctness.
All 55,447 rows are accounted for and all 39 classes remain in train/validation.
No test predictions were calculated and no test rows were reassigned.

**The draft is intentionally `training_ready: false`.** Physical identities
remain unresolved for 14,336 rows. Nine classes have no directly resolved
author identities: background, all four corn classes, grape healthy, squash
powdery mildew, tomato target spot and tomato mosaic virus. Other classes also
have partial gaps. Unknown filenames/singletons are not proof of distinct
leaves. Of the draft validation rows, 2,704 have direct author identities and
2,147 do not. Zero overlap of known components does not certify the latter.
The older sealed test was also not guaranteed leaf-independent for historical
models; preserving it does not retroactively validate those models.

## Files to resume from

- `artifacts/independence_v1/independence_audit.json`: complete counts and leaked IDs.
- `artifacts/independence_v1/lineage_verified.json`: accepted original-file/leaf mapping.
- `artifacts/independence_v1/coverage.csv`: coverage for every official class.
- `artifacts/independence_v1/unresolved_development_review.csv`: missing-identity review queue, excluding sealed-test rows.
- `artifacts/independence_v1/grouped_split_draft.json`: deterministic, audited draft; not a training manifest.
- `scripts/resolve_leaf_metadata.py`, `scripts/build_grouped_split.py`: reconstruction/audit code; existing outputs are protected against overwriting.

The first `lineage.json` used a faulty shared concurrent ZIP handle and is
rejected. It does not indicate corrupt source images. Only the subsequent
zero-error `lineage_verified.json` is used by the grouped draft.

## Next block as recorded at the v1 handoff (see current update above)

1. Resolve missing physical leaf/scene identities from acquisition metadata or
   reviewed source evidence. Keep inferred/provisional groups explicitly marked.
   Do not silently certify all 39 classes from the partially covered author map.
2. Integrate the accepted grouped manifest and quarantine into the dataset
   validator, preserving sealed-test IDs and full row accounting. An independently
   evaluated author-resolved cohort must be reported separately from the full
   39-class partially resolved cohort; it cannot replace it without disclosure.
3. Train fresh weights on an approved repaired split, with fixed profiles and
   repeated seeds. Old weights have seen siblings and must not warm-start the
   new validation experiment. Compare splits separately, never as interchangeable
   accuracy improvements. Test performance remains reserved.
4. Check inference mode, batch-size/order consistency and BN sensitivity on the
   corrected protocol before changing architecture or chasing 99%.

The research `train_v1` path now blocks the known-leaking historical manifest
unless explicitly marked as a historical-control reproduction. Incomplete
protocols are rejected. The override does not certify independence. Do not run
the legacy `train_official` entry point for a new independent experiment.
Coordinate data/split work with Farhan and training/evaluation with Zain;
Vivaan retains architecture ownership. No teammate messages, commits, pushes
or merges were made.

Source: [authors' grouping metadata](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf_grouping).
