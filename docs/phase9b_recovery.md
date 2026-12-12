# Phase 9B — source recovery and acquisition result

2 November 2026. Bounded recovery pass completed. **Newly verified independent
leaves: 0; images admitted for training/evaluation: 0. No fit launched.**

This pass recovered evidence rather than repeating the earlier search. All 33
PlantWild v2 Cherry powdery mildew files were retrieved by archive byte ranges,
SHA-256 hashed and matched byte-for-byte to v1. The original v1 `url_record.json`
was recovered and **33/33 source-page URLs restored**. Source URL recovery is not
proof that the linked page is the original photographer or that its label is true.
The recovered readme explicitly documents this URL record. The full v1 Cherry
image subset was also downloaded for comparison; unrelated image classes were
not downloaded. Scripts, archive offsets, hashes and page-access results are
preserved under `artifacts/phase9b/`.

## Evidence and admission

| Source | Inspected evidence | Result |
| --- | --- | --- |
| [PlantWild official archive](https://huggingface.co/datasets/uqtwei2/PlantWild) | 33 v2 images; 33 exact v1 matches; 33 restored URLs; EXIF present in 3 images; actual source pages requested | 13 rejected for conflicting provenance or related duplicate; 20 provisional, none verified |
| [USU](https://extension.usu.edu/planthealth/research/cherry-powdery-mildew-in-utah) | Downloaded and reviewed figures 1,3,4,5,6,7: six foliar photographs in an expert-authored Cherry article | Six provisional image records, not six established subjects; identities and training permissions unresolved |
| [PNW handbook](https://pnwhandbooks.org/node/2470/print) | Three reviewed foliar photographs credited to Jay W. Pscheidt, dated 1989, 1997, 2016 | Three provisional records; distinct dates support separate acquisitions but are not complete specimen provenance or permission |
| [UC IPM individual record](https://ipm.ucanr.edu/PMG/P/D-SF-PCLA-FR.002.html) | Downloaded image shows fruit; individual record identifies fruit despite the gallery's leaf alt text | Rejected for the leaf experiment |

Inventory totals: **43 records, 29 provisional, 14 rejected, 0 verified**.
“Rejected” means unsuitable for this experiment on current evidence; it is not
an independently certified alternative botanical diagnosis. The 114 v1 Cherry
files are supporting cross-reference material, not 114 new subjects admitted.

## Material label problems recovered

* `google_0018`: photographer page title identifies **spider-mite activity on a
  bean leaf**, not Cherry powdery mildew. The response is preserved locally.
* `google_0055`: embedded image description identifies **willow powdery mildew
  on Salix caprea**, while the recorded stock URL describes Cherry leaf spot.
  This is internally conflicting provenance, not a reliable Cherry diagnosis.
* `google_0024`: source article is [rose black spot](https://www.gardenersworld.com/how-to/solve-problems/rose-black-spot/);
  EXIF credits Paul Debois. Candidate `51` visibly repeats the same scene with
  different encoding/overlay; dHash distance is zero. Do not treat them as two leaves.
* Recovered Chinese page titles for `2` and `25` explicitly concern apple powdery
  mildew; `44` concerns rose powdery mildew; `107` asks about mildew on rose.
  Translations are AI-assisted, with original titles retained for review.
* Other exclusions have conflicting apple, rose or curry-leaf URL context without
  complete accessible original records. Those reasons are distinguished in the
  manifest from directly read page titles or embedded descriptions.

The official expert-refinement claim does not override these record-level
conflicts. Conversely, these observations do not prove that every remaining
candidate is wrong, or that the original PlantVillage labels are wrong.

## Duplicate and provenance limits

SHA-256 establishes all v2-to-v1 matches. Candidate Git blob hashes were checked
against the existing capped canonical PlantVillage listing: no match was found
within that listing. This is **not exhaustive PlantVillage exclusion**. A CPU
64-bit dHash screen across 33 candidates and 10 university reference images
flagged the `51`/`google_0024` pair; visual review supports same-scene duplication.
Other views/crops can evade this screen. No-match does not establish independence.
No protected image pixels, sealed test or quarantine were opened.

Access failures, security pages and removed pages are retained in
`source_page_audit.json`; HTTP success alone was not treated as valid provenance.
Most files lack useful EXIF, and none establishes a verified plant/leaf/session
identity. No source licence has been interpreted as blanket training permission:
PlantWild declares CC BY-NC-ND 4.0, while linked stock/photographer rights can
require clarification. University caption credibility does not automatically
establish permission to train on or redistribute photographs.

## Decision and concrete next action

**Astra's matched-diversity experiment is not yet executable.** There is no
certified pool from which to preassign both replacement training subjects and a
separate independent evaluation cohort. Arbitrarily splitting 33 files would
hide label and independence failures. No cohort assignment was manufactured.

The most credible acquisition route is the named PNW photographer/curator and
USU plant-health authors, requesting original expert-diagnosed foliar records,
permission and leaf/plant/session identifiers. The PNW dates offer a particularly
concrete starting point. Ask PlantWild's authors to clarify the recovered label
conflicts and supply original annotation/identity records; do not treat that as
likely to rescue all 33. Ready-to-send enquiries are in
`docs/phase9b_curator_enquiry.md`; **none has been sent**.

If records become available, prospectively reserve external leaves by plant and
session before model scoring. Decide cohort size based on the desired uncertainty
in leaf-level recall, not photo count. Keep 49 training slots, replace repeated
views, pin Phase 7 per-slot weights and approximately 182 expected Cherry draws,
retain 128×128/seed42/architecture and all other classes. The detailed exposure
confounder is documented in `docs/phase9_feasibility.md`. Use the existing Phase 7
model as control. External positives support recall only; obtain verified healthy
Cherry/lookalikes before reporting external precision or false-positive rates.
Source-domain changes still limit a claim of pure leaf-diversity causation.

Farhan owns acquisition, Zain training/evaluation, Vivaan architecture. No code in
the coursework pipeline was changed; no training, commits, pushes, external
messages or Phase 7/8 artifact writes were performed in this pass. AI assistance
covered retrieval, hashes, source-title translation, visual triage and manifest
construction; it did not certify disease or unknown specimen identities.

## Deliverables

* `artifacts/phase9b/candidate_inventory.csv` and `.json`: identifiers, original
  references, hashes, label/identity evidence, licence uncertainties and status.
* `artifacts/phase9b/plantwild_contact_sheet.jpg`: all 33 numbered candidates.
* `artifacts/phase9b/extension_contact_sheet.jpg`: ten university reference images.
* `artifacts/phase9b/url_record.json`, archive directories and source-page snapshots:
  reproducible provenance trail.

Contact sheets are local audit material; permissions for publication or external
redistribution have not been established.
