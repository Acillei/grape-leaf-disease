# TASK-04 report

## Scope

This delivery implements the frozen data-preparation contract and its output schemas. It does not run model training.

## Completed

- Added `scripts/task04_manifest.py` for SHA-256, pHash-64, Union-Find grouping, conflict logging, frozen holdout, development CV manifests, XAI sampling, checksums, QC and go/no-go outputs.
- Added all required manifest/result paths with stable headers and explicit not-run status.
- Added before/after filtering class counts to `results/class_distribution.csv`.
- Added image integrity metadata (`image_id`, dimensions, corruption flag), 15-fold leakage checks, paginated contact sheets, manifest checksums, and review-decision input.
- Added `TASK_04_Data_Preparation_v2.ipynb` as the current Colab runner with Hub-API revision locking, safe clone target handling, review upload, and ZIP recovery; the original notebook remains for history.
- Recorded source, configuration, license, grouping, leakage-control and split decisions in `docs/data_card.md` and `docs/protocol_changelog.md`.

## Not completed / blocked

The workspace contains no Hugging Face export, no exact dataset commit, and no existing dataset metadata containing valid leaf IDs. Therefore no image counts, split membership, contact sheets, or QC values can be truthfully produced yet. The generated `NO_GO` status is intentional and does not represent a model result.

Unit tests are isolated under `tests/` and use temporary synthetic images only; they never touch research data.

The test controller found the test file but no configured VS Code test items, so the unit test command was not executed in this environment. Static diagnostics report no errors for the TASK-04 script or isolated test file. No commit or push was performed.

## Re-run command

Create a CSV with `path,label` and optional `leaf_id`, pointing to the downloaded `color` images, then run:

```powershell
python scripts/task04_manifest.py --source-csv <source.csv> --dataset-revision <commit-sha> --out-root .
```

Review `results/near_duplicate_candidates.csv` and any `REVIEW_REQUIRED` status before using the manifests for modeling.
