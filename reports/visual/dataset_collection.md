# Visual dataset collection and review protocol

## Current inventory and provenance

Run `.venv/bin/python src/data/validate_visual_dataset.py` to refresh `dataset_manifest.csv`, `dataset_statistics.json`, `deduplication_report.json`, `duplicate_pairs.csv`, `split_leakage_report.json`, and `label_conflicts.csv`.

The current repository has 460 captured, readable screenshot records: 407 labeled legitimate and 53 labeled phishing. The original visual training partition is 330 pages (293 legitimate, 37 phishing); the website-hash validation/test partitions are 76/54 pages. All existing screenshots are expected to be 1280×800. The exact host count and approximate registrable-domain count are in `dataset_statistics.json`; the domain count uses a small bundled suffix table and is explicitly an estimate, while hostnames are normalized exactly by lowercasing and removing a leading `www.`.

Current audit result: 451 unique normalized hostnames and 448 estimated registrable domains. There are 9 exact duplicate groups (22 images), including 5 exact duplicate pairs crossing the existing split boundary; 125 additional dHash-near pairs at Hamming distance ≤2 include 29 cross-split pairs. No hostname crosses the split. Nine images are near-uniform/blank. One exact-image group contains inconsistent legacy labels. The fixed test data were not modified. These pre-existing cross-split duplicates mean the strict validator correctly exits nonzero until the leakage is addressed through a future split redesign that preserves the test set.

`data/url_lists/urls.csv` has 1,100 rows (800 label 0, 300 label 1). Its generation code samples label-0 candidates from the first 300,000 Tranco domains and label-1 candidates from the OpenPhish community feed. This is URL-source provenance, not screenshot-level verification: a Tranco rank does not prove benign content, and a phishing feed record does not prove the current rendered page still shows a phishing workflow. Legacy `shot.json` records lack capture timestamps and per-image label evidence, so all current labels are marked `legacy_source_label_unreviewed` in the generated manifest.

Exact image duplicates are grouped by SHA-256. A 64-bit difference hash with Hamming distance ≤2 is a near-match review signal only; visually common blank/error/template pages can collide. Current duplicate counts, IDs, dimensions, blank/uniform-image flags, and split overlaps are written by the validator. The validator never edits the existing images, the original metadata, or the fixed test membership.

## Candidate source review

See [source_review.md](source_review.md) for source formats, screenshot availability, labeling limits, license/access notes, and decision details. In short: PhishTank, OpenPhish, URLhaus, and Tranco primarily give URLs/domains or threat indicators, not bulk image labels; a URL list must not be used as a final screenshot label. Existing actual screenshot corpora may be more efficient, but require license/revision/provenance and duplicate checks before staging. No external image dataset was downloaded or imported in this run.

## Candidate creation

The input list currently has no new hosts after excluding every hostname already represented in the collection attempts. The candidate builder therefore produced an empty `data/visual_staging/candidates.csv`; it does not visit sites. Supply pinned, offline exports to add genuinely new sites:

```sh
# PhishTank online-valid CSV: download through its official developer endpoint,
# using your own registered key in the command environment only; never put it in a file.
# Record the downloaded list ID/date separately and pass the local CSV path.
.venv/bin/python src/data/build_visual_candidates.py \
  --input data/url_lists/urls.csv \
  --phishtank-csv /path/to/online-valid.csv \
  --phishtank-list-id YOUR_RECORDED_LIST_DATE_OR_ID \
  --tranco-file /path/to/pinned-tranco-top-1m.csv \
  --tranco-list-id YOUR_TRANCO_LIST_ID \
  --output data/visual_staging/candidates.csv
```

The helper accepts only PhishTank rows marked verified and online; it records that as candidate evidence, not final truth. Tranco domains are also candidate sources only. The helper filters query strings, fragments, and user credentials to avoid persisting URL tokens or personal values; removes hosts already attempted in `data/collected`; reserves host buckets `>=85` for the fixed test split; and keeps at most one URL per hostname. It samples with seed 42, prioritizing distinct hosts. If you do not have a pinned export, do not fabricate its list ID; record the exact date/source in your candidate evidence.

## Safe screenshot capture

The collector writes images to `data/visual_staging/images/` and metadata to the separate `data/visual_staging/manifest.csv`. `data/` remains ignored by Git. It uses a headless Chromium browser with a fresh context per URL, downloads disabled, service workers blocked, public-address request checks on every routed request/redirect, media and font requests aborted, and a fixed 1280×800 viewport. It waits for load plus 1.2 seconds and captures only 2xx pages. It does not click, type, submit, download, or save HTML. A 750 ms default delay separates requests. This is controlled rendering, not a substitute for OS/container network isolation; run it in a disposable environment with outbound network policy when capturing hostile candidates.

```sh
.venv/bin/python src/data/collect_visual_staging.py data/visual_staging/candidates.csv
```

The collector reuses one browser, resumes from the staging manifest, skips already attempted candidate IDs, recognizes exact/near screenshot matches against both staging and the legacy image collection, and refuses hostnames assigned to the fixed test bucket. It never writes an approved `label`; all captures start `pending_review`. A candidate can be captured and still be a blank page, a takedown, a CAPTCHA, a redirect, an error, or unrelated to its source feed.

## Importing an existing screenshot corpus

For a locally acquired, permitted corpus, create a metadata CSV with `image_path,url,label,source_record_id,label_evidence` and optionally `captured_at_utc`. The importer reads image files only; it does not open archive members other than the explicitly listed images, or read HTML. It re-encodes to PNG, preserves the source image SHA-256, records the dataset revision and license/access terms, compares exact and near duplicates with existing images, and leaves every imported label pending manual review. It accepts images from 320×200 through 20 megapixels; nonstandard dimensions are reported and retained, while near-uniform images and duplicates cannot count toward approved targets.

```sh
.venv/bin/python src/data/stage_visual_corpus.py data/visual_staging/source_manifest.csv \
  --source "Dataset name" \
  --source-revision "DOI, release, or commit" \
  --license "License identifier and access terms"
```

The source manifest must be built from the chosen dataset's own image/label metadata. The script does not download corpora, infer source URLs, or treat a repository label as final approval. Add each source URL and any attribution obligations to `source_review.md` before import. The existing workspace contains no such image corpus archive or pinned external screenshot manifest, so this importer has not yet staged any external images.

No live pages were visited and no new screenshots were collected for this deliverable. The previously existing 460 screenshots are the only current images. The expansion targets remain 300 manually approved phishing screenshots and 500 manually approved legitimate screenshots. From the legacy feed labels alone, there are 53 phishing and 407 legitimate candidate images, but **zero have the new manual-review approval status**. Therefore, against a verified target, 300 phishing and 500 legitimate approvals remain.

## Human label review

Open only the staged PNG image for review, not an archived/live HTML file. Review the screenshot and the cited evidence together. For phishing, record visible brand impersonation and a credential/payment collection or other clear deceptive flow, plus the threat-source record. A verified URL can now serve an unrelated page. For legitimate, verify the first-party hostname/content; Tranco popularity alone is insufficient. Mark uncertain, parked, error, CAPTCHA, inaccessible, or out-of-scope pages `rejected` or leave them pending.

In `data/visual_staging/manifest.csv`, a reviewer may set `label` to `0`/`1`, `label_status=approved`, and fill `reviewer`, `reviewed_at_utc`, and `review_notes`; retain `label_evidence`. Only records with all approval fields, a captured nonduplicate image, valid dimensions, and no quality flags count toward targets. Run the validator after review. Conflicting labels for the same hostname or exact image are reported and should be resolved before merging. Do not move staging images into training or alter the fixed test set until review is complete.

## Validation and leakage controls

```sh
.venv/bin/python src/data/validate_visual_dataset.py
# Optional release gate; expected to report the pre-existing exact-copy split issue until resolved.
.venv/bin/python src/data/validate_visual_dataset.py --strict
```

The validator hashes every image, computes a difference hash, checks decodability, 1280×800 dimensions and near-uniform blank images, reports host and exact-duplicate train/validation/test leakage, checks approved-label consistency, and reports staging host/exact-image overlap with the fixed test. `--strict` exits nonzero on host leakage, cross-split exact copies, or approved-label conflicts. Near-hash pairs are emitted for review because the simple perceptual hash can group unrelated templates.

The legacy fixed test must remain byte-for-byte and membership-stable. New staged data are not assigned any split. When approved data are later incorporated, keep all records sharing a hostname or exact image hash in one development group, and exclude any host or exact image already present in the fixed test. Never promote a staged test-host record into train/validation.
