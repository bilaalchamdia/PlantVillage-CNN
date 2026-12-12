# Phase 9: independent Cherry data feasibility audit

Audit date: 2 November 2026. Decision: **data gate not passed; no training launched**.
This is a bounded public-source and metadata audit, not proof that suitable data do not exist.
The full supplied Astra review and Phase 9 directive were read. No training code,
model, historical result or partition was changed. No external image pixels were
downloaded for this audit, and the sealed test was not inspected.

## Scientific assessment

Insufficient independent-leaf diversity is the strongest supported explanation:
49 training photographs represent seven leaves, with 44 views from two leaves;
perfect training recognition does not transfer to four held-out leaves. Phase 6
CV failures on leaves 5, 26 and 63 support a broader transfer problem. Acquisition,
background, severity and morphology remain entangled with identity. None is a
demonstrated isolated cause. CV used a different recipe and is not replication
of the final model. Multiple seeds do not create additional validation subjects.

The capped sampler still gives about 69% of Cherry exposure to two leaves; its
failure does not exclude all sampling policies. Nevertheless, repeated fits and
the terminated native-resolution run give no positive evidence for another
architecture/resolution grid. New verified subjects are the most justified next
intervention, conditional on data quality and an independent evaluation cohort.

## Candidate-source ledger

| Source | Evidence | Admission decision |
| --- | --- | --- |
| Code Institute / cherry-leaves mirror | In a capped 1,000-file listing, 527 Git blob hashes exactly match canonical PlantVillage files; 473 filenames contain flipLR. Kaggle metadata reports licence Unknown. | Reject as evidence of new subjects. The listing is not a full dataset census. |
| Kozlu | The original paper explicitly says its powdery mildew examples were added from PlantVillage. Other orchard classes do not establish new diseased Cherry subjects. Kaggle reports MIT. | Reject powdery mildew component as independent acquisition. |
| PlantWild v2 | ZIP directory lists **33 Cherry powdery mildew JPEGs** and 107 Cherry leaf-spot JPEGs. No non-image metadata files are present in the archive. Authors report agricultural-expert refinement; dataset licence is CC BY-NC-ND 4.0. | Best lead, but not admitted: physical leaf/plant/session identities, original-source correspondence and duplicate exclusion remain unresolved. Establish permissions for intended use and redistribution; do not assume licence means either unrestricted use or a blanket ML prohibition. |
| PlantDoc | General Cherry leaf category does not provide a Cherry powdery-mildew-specific verified cohort. | Do not relabel generic Cherry images as this disease. |
| Roboflow HBS cherry-disease-detection | Public multi-disease image collection; no verified leaf/session provenance established in this review. | Candidate only; image/version counts are not independent subject counts. |
| University extension photographs | Expert-captioned foliar examples exist; multiple figures can depict one leaf, and fruit/microscopy images are not interchangeable with leaf photographs. | No documented independent cohort or applicable image permissions established. |

Primary sources: [PlantWild project](https://tqwei05.github.io/PlantWild/),
[official download](https://huggingface.co/datasets/uqtwei2/PlantWild),
[PlantWild paper](https://arxiv.org/html/2408.03120v1),
[Kozlu paper, dataset section](https://dergipark.org.tr/en/download/article-file/3808310),
[Code Institute template](https://github.com/Code-Institute-Solutions/milestone-project-mildew-detection-in-cherry-leaves),
[canonical PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset),
[PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset),
[Roboflow candidate](https://universe.roboflow.com/hbs/cherry-disease-detection),
[USU expert page](https://extension.usu.edu/planthealth/research/cherry-powdery-mildew-in-utah).

PlantWild's paper describes web sourcing and multi-annotator/expert label checks.
That supports annotation credibility, but does not supply the per-image physical
identity or acquisition verification needed here. The 33 filenames are candidate
records, not 33 certified independent leaves. Exact/perceptual deduplication of
those images has not been completed. It would not alone prove leaf independence.

Saved metadata, source URLs and hashes are in `artifacts/phase9/`. The ZIP audit
read the central directory using HTTP ranges, not the image payloads.

## Feasibility calculation and blocker

Currently admitted new independent, disease-verified leaves: **0**. Consequently
there are **0** admitted for training replacement and **0** reserved for an
independent external cohort. Actual independent counts among candidates are
unknown. For a design replacing k repeated photographs with k new leaves and
reserving m independent evaluation leaves, at least k+m eligible leaves are
needed, with plant/session separation also satisfied. Neither quantity can yet
be certified; no defensible sample allocation or power claim follows from 33
unverified filenames. Evaluation sample size must be chosen for uncertainty at
the leaf/plant level, not the number of photographs.

Next data work for Farhan: obtain original-source records for PlantWild's 33
candidates, or prospectively acquire new leaves with expert disease assessment.
Record species/cultivar, leaf and plant identity, acquisition session/source,
date, diagnostic method/reviewer, original hash and applicable permissions.
Resolve uncertain diagnoses and repeated views before assigning cohorts. Use
existing protected fingerprint metadata to screen against all original
partitions without opening sealed-test images; uncertain matches stay excluded.
No source owner or teammate has been contacted by the agent.

## Conditional matched experiment: confounders to resolve first

This is a design recommendation, not a launched or final preregistered experiment.

1. Keep 49 Cherry photograph slots and all other classes unchanged. Replace
   preselected repeated-view slots, chosen without model predictions, with
   verified new leaves. Keep 128×128 V1, seed 42 and the Phase 7 recipe.
2. **Pin Phase 7 per-slot sampling weights and the sampling RNG policy.** Merely
   recalculating cap3 with the new group sizes changes exposure as well as data.
   Each old 22-photo-group slot receives about 63.15/22 = 2.87 expected draws;
   an old singleton receives about 11.14. Preserve these slot weights and the
   approximately 182.02 total Cherry draws. Record real new group identities
   separately; never assign fake original IDs to force the sampler.
3. Illustrative confounder: replacing five views from each large group with ten
   distinct leaves produces groups 17,17 plus 15 singletons. Uniform group
   allocation fits the existing expected cap, giving roughly 182.02/17 = 10.71
   draws to each singleton: about 3.73 times an original replaced-slot weight.
   Recomputing the sampler would therefore violate the intended matched exposure.
4. Freeze external evaluation membership before either model scores it. Separate
   plants and acquisition sessions where possible; keep it out of checkpoint
   selection. Evaluate historical Phase 7 and the one candidate on the same
   prospective cohort, alongside unchanged all-39-class E validation harm checks.
5. A positive-only Cherry cohort measures sensitivity/recall, not useful
   specificity or full-population precision. Include independently verified
   healthy Cherry and relevant lookalikes for false-positive assessment. Report
   image and equal-leaf recall, paired leaf outcomes and cluster uncertainty.
6. Fixed scheduler/stopping rules do not imply identical realised learning rates
   or computation. Record those differences. Adding external leaves also changes
   acquisition domain: this tests a diversity-plus-source intervention, not pure
   identity diversity. Isolating identity causally would require matched
   acquisition conditions and potentially a separately authorised paired design.

The external branch remains exploratory pending coursework permission. Zain owns
training/evaluation coordination; Vivaan's architecture and the mandatory
PlantVillage-only pipeline remain available unchanged. No further fit is justified
until the data gate passes. Sealed test and quarantine are not acquisition pools.

## AI-assisted contribution and limitations

AI assistance performed literature/source review, metadata retrieval, filename
and Git-blob comparison, saved-log interpretation and experimental-confounder
analysis. It did not provide botanical certification, establish unknown physical
identities or conduct an independent clinical/pathology assessment. Candidate
admission remains blocked rather than treating AI visual judgement as verification.
