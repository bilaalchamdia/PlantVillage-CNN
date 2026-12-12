# Preparing a source-only submission candidate

`scripts/package_submission.py` packages a **trusted local Git archive**, checks its
declared commit against the requested full commit ID, and produces a deterministic
ZIP with a separate JSON receipt. It never runs Git, authenticates, uploads, or
changes the source tree. It requires only Python 3.10+ from the standard library.

This is a source package, not a declaration that the coursework is ready to submit.
Issue #4 still needs the integrated revision, tests and human review, report,
deployment/demo evidence, model retrieval instructions, experiment records and
reviewed contribution/disclosure statements. The original trained checkpoint and
dataset travel separately and are deliberately rejected by this packager.

## Export the intended revision yourself

First identify the agreed integrated release commit. The commands below **do not
commit or push**, and `git archive` exports committed content only. Uncommitted work
will not be included. Run them from the repository root after the intended changes
have been committed and reviewed:

```sh
git status --short
git log -1 --format='%H %s'
```

Check that the printed revision is the agreed candidate. Then export that exact
revision to a new temporary directory (avoid sharing an archive from an unrelated
or unreviewed branch):

```sh
release_revision="$(git rev-parse HEAD)"
release_export_dir="$(mktemp -d "${TMPDIR:-/tmp}/plantvillage-source.XXXXXX")"
git archive --format=tar --output="$release_export_dir/source.tar" "$release_revision"
python3 scripts/package_submission.py \
  --source-tar "$release_export_dir/source.tar" \
  --revision "$release_revision" \
  --output "$release_export_dir/package"
```

The program prints the destination, file count, ZIP size and SHA-256. The destination
contains `PlantVillage-CNN-source.zip` and `receipt.json`. Preserve both together.
No dataset, checkpoint or historic experiment folder needs to be copied into this
export. If a forbidden file was accidentally committed, the packager fails rather
than quietly producing a different source tree; correct that separately and export
the appropriate reviewed commit.

## What is checked

- The supplied full commit ID matches the tar's Git-archive PAX comment. This is a
  consistency check, not authentication: an arbitrary tar author could forge it.
- Archive paths are safe and portable. Duplicate paths, case collisions, symlinks,
  hard links and special device files are rejected. Input contents are never run.
- Known data, checkpoint, environment/cache and credential filenames are rejected.
  Unrecognised source-file types also fail. Documentation PNG/SVG assets are allowed.
- A limited content scan rejects recognisable private keys, GitHub tokens and AWS
  access-key identifiers. It cannot establish that every possible secret is absent.
- Every included file has its byte size, normalised file mode and SHA-256 recorded.
  The completed ZIP is reopened and its file hashes verified before publication.
- Timestamps, ordering and ZIP storage are fixed, so the same input produces the
  same ZIP bytes. The source tar's hash is also recorded; tar metadata can differ
  even when packaged source content is identical.

The default maximum is **500,000,000 bytes**, a provisional conservative team target
following the lecturer's size query, **not a confirmed coursework rule**. Both total
source bytes and ZIP bytes must fit. The receipt and separately submitted report,
video or other deliverables are outside that ZIP limit; confirm the actual combined
submission rules. A different confirmed cap can be supplied using `--max-bytes`.

## Final QA still required

The receipt intentionally says `source_only_candidate_not_release_signoff` and lists
pending evidence. It does not install dependencies, start the app, load weights,
open the sealed test, evaluate predictions, validate public access or certify the
report. Zoran should perform those agreed release checks on the exact candidate.
Do not tick Issue #4's archive/sign-off checkbox merely because packaging succeeds.
