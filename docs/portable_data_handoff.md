# Portable Protocol E data handoff

This is a metadata integrity handoff for Farhan, Zain and Zoran. It preserves
the Protocol E partition used by the selected Phase 10 model exported in
Phase 12. It does not evaluate the model or certify the final release.

## Why a replacement was needed

The original `Protocol-E-evaluation-metadata.zip` contains the E manifest,
selected-model configuration, parent manifest, E draft, reconciled lineage and
a text handoff. The lineage and acceptance records reference further files
that the original ZIP omitted. Their paths are absolute paths from the
original workstation. Consequently, that ZIP alone cannot reproduce the
existing provenance checks on a teammate's computer.

The replacement bundle preserves the original JSON/CSV bytes and adds a
relocation index. The verifier resolves references only inside the received
bundle. It checks the recorded hashes, known identity links, row accounting,
class mapping and Phase 5/6 acceptance evidence. It never silently falls back
to the original workstation's paths.

## Trusted identifiers

Check these against the repository's approved selected-model configuration,
not merely against a digest delivered inside an untrusted bundle.

| Item | Expected value |
|---|---|
| Dataset | `DScomp380/plant_village` |
| Dataset revision | `5ce680f815ea9fab7b6f8346ae4c71e7099696a5` |
| E manifest SHA-256 | `b862a2c623ed5965b4ab23bfa160d438471d90953deb882be510ad37bfa04fde` |
| Selected config SHA-256 | `e3569b89c2597b6ba1f4f09b8a57e32d282984bd662bbe8a1000d9915dba54a1` |
| Inference checkpoint SHA-256 | `4db40b76f1788373ad0de09a0b0607f2a9fab9b4be0d61bd44348cd4b79a8fa0` |

The checkpoint remains a separate transfer; it is not included in the metadata
bundle or source submission archive.

## Build and verify

Run these commands from a checkout containing the new handoff scripts, with the
project installed in its Python environment. The package imports PyTorch even
though this verifier does no tensor computation. Paths below are relative to
that checkout; use `--help` to see the CLI options.

On the original workstation, create a **new** destination; both commands refuse
to overwrite existing artifacts:

```sh
python -m scripts.prepare_data_handoff \
  --output artifacts/release_qa/Protocol-E-portable-metadata \
  --zip artifacts/release_qa/Protocol-E-portable-metadata.zip
```

Recipients should extract the ZIP into an empty directory. From the project
checkout, verify that extracted bundle using the trusted digests above:

```sh
python -m scripts.verify_data_handoff \
  --bundle /absolute/path/to/extracted/Protocol-E-portable-metadata \
  --manifest-sha256 b862a2c623ed5965b4ab23bfa160d438471d90953deb882be510ad37bfa04fde \
  --config-sha256 e3569b89c2597b6ba1f4f09b8a57e32d282984bd662bbe8a1000d9915dba54a1 \
  --report /absolute/path/to/new-verification-receipt.json
```

Success is `metadata_verified_only` with both external digest checks true.
Keep the newly generated receipt; do not rely solely on a report shipped inside
the ZIP. The script can verify a bundle anywhere on disk and does not need
access to the original absolute provenance paths. Failure should be investigated
before evaluation, not bypassed by editing the manifest or disabling checks.

| Frozen partition | Rows |
|---|---:|
| Train | 22,186 |
| Validation | 4,776 |
| Reserved test | 8,319 |
| Quarantine | 20,166 |
| Total | 55,447 |

All 39 classes remain in each modeling partition. Quarantined records
intentionally share known components with the reserved test; they are excluded
from training and validation. Do not treat that expected relationship as a
reason to delete quarantine or move test rows.

## Scope and limits

- Full physical-leaf independence remains **uncertified**. Known identity and
  duplicate constraints are checked; missing identities cannot be established
  by checking metadata. In the frozen manifest, 12,932 of 55,447 rows have
  unresolved physical identities, including 1,894 validation rows.
- Source-label agreement does not independently verify botanical diagnosis.
- One personal instruction attachment referenced by the preregistration is
  explicitly excluded. The preregistration itself and the evidence used by
  the validators remain included. The verifier must not exempt arbitrary
  missing evidence under that exception.
- Pixel data and model weights are never opened by this verifier. A successful
  result does not verify the transferred pixel cache, inference or predictive
  accuracy, and does not unseal the test set.
- The existing `inspect_manifest()` training path is unchanged. Use the new
  verifier for this handoff; do not rewrite the frozen manifest's paths or
  claim the unchanged training entrypoint is now portable.

## Before Zain's final evaluation

Use the verified E manifest, not a newly generated random split or the older
`independence_v3` partition. Preserve test row order and membership. Obtain the
original `artifacts/official_cache_v1/pixels.uint8` separately and verify that
it is the correct transferred cache before scoring. Its expected size is
`55,447 * 3 * 128 * 128 = 2,725,330,944` bytes, but size alone does not verify
content or row order. The recorded `pixel_sha256` values hash original RGB
images and their dimensions; they are **not** hashes of the resized cache rows.

Zain's evaluation should record the checkpoint/manifest digests, exact row
count, losses, full 39-class metrics, confusion matrix and error analysis. The
existing metrics code already supplies top-5 accuracy. Model selection must
remain frozen before final test evaluation. Record any test results produced
by teammates separately; this handoff performs no test inference.

## Contribution and release status

These handoff tools and checks were developed with AI assistance under
Vivaan's direction. Their creation does not imply that Farhan authored the
historical split or that Zoran has already signed off. Each owner should review
the actual evidence before marking the corresponding item in Issue #4 done.

The integrated release revision, successful final QA run, public Space,
assembled report, reviewed contribution statements and final submission remain
separate acceptance inputs. See `docs/submission_packaging.md` for the
source-only packaging tool.
