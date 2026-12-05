# TASK-04 data card

## Source

Dataset: `mohanty/PlantVillage` on Hugging Face, configuration `color` (original RGB images). The dataset card reports 54,306 images, pre-defined 80/20 train/test splits preserving leaf grouping, and license `CC BY-SA 3.0`.

Source: <https://huggingface.co/datasets/mohanty/PlantVillage>

The exact revision used must be recorded in `results/manifest_validation.json` when the source export is supplied. `main` is not accepted as a reproducibility substitute for a commit SHA.

The Colab notebook resolves the requested revision through the Hugging Face Hub API, records the resulting commit SHA in `results/source_provenance.json`, and passes that SHA to `load_dataset`.

## Labels retained

`Black rot`, `Esca`, `Leaf blight`, and `Healthy`. All other labels are excluded.

## Grouping and leakage control

Groups are formed with Union-Find from valid `leaf_id`, exact SHA-256 matches, and same-label 64-bit pHash pairs with Hamming distance ≤4. Hamming distance 5–6 is retained in `results/near_duplicate_candidates.csv` for contact-sheet review. Cross-label near-duplicate candidates are recorded in `results/label_conflicts.csv`; they are not silently merged. Missing leaf IDs get unique fallback IDs and are never collapsed into one group.

## Frozen evaluation design

Holdout is the first fold of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Development-only CV uses five folds with seeds 42, 123, and 2026. The XAI subset is 160 Test images, 40 per class, sampled without replacement with seed 2026. No data augmentation is used.

## Current status

The workspace has no downloaded/exported dataset snapshot, so counts, manifests and QC are currently headers/status placeholders. No scientific result is implied.
