# Protocol changelog

## v1.0 — TASK-04 / protocol freeze

- Source fixed to Hugging Face `mohanty/PlantVillage`, configuration `color`.
- License recorded as CC BY-SA 3.0; exact dataset revision is mandatory.
- Holdout fixed to the first fold of 5-fold StratifiedGroupKFold, shuffle=True, random_state=42.
- Development CV fixed to 5 folds with seeds 42, 123, and 2026.
- XAI subset fixed to 160 Test images, 40 per class, seed 2026, without replacement.
- No data augmentation.
- Grouping fixed to valid leaf IDs, exact SHA-256, and same-label pHash-64 Hamming ≤4; Hamming 5–6 requires contact-sheet review.
- Cross-label conflicts are reported, never silently merged.
- No tuning and no 84-run experiment are part of TASK-04.
