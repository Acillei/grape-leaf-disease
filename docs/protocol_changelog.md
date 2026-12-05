# Protocol changelog

## v1.1 — 2026-12-05, approved before training
- TASK-04 data, revision, manifests and group split unchanged.
- M1–M3: two configurations each (SVM C=1,10; CNN LR=0.001,0.0005), 15 epochs maximum, patience 5. 69 main fits plus 18 M0 fits; pilot separate.
- H1 M2 > M1 Macro-F1; practical delta 0.02. M3 descriptive; group bootstrap 2000 and paired group permutation 5000, seed 2026.
- XAI: pilot 12 validation images, final 20 from locked 160, KernelSHAP 256 samples and 30 training background images, Grad-CAM. No calibration or quantitative occlusion; background analysis exploratory only.
- No Test access during pilot or tuning. Time estimate from pilot plus 30% reserve. Preserve errors and negative results.
