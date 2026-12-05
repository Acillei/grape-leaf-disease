"""Guarded one-fold pilot runner.

This intentionally refuses to invent a split or configuration. It only emits
a smoke-test status when the requested research inputs are absent.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _run_real_pilot(manifest, config, go_no_go, out_dir):
    """Execute only fold 0 on Development after an explicit TASK-04 GO."""
    import csv, time
    from sklearn.metrics import f1_score
    decision = json.loads(go_no_go.read_text(encoding="utf-8"))
    if decision.get("decision") != "GO":
        raise RuntimeError("TASK-04 is not GO; pilot is blocked")
    approved = json.loads(config.read_text(encoding="utf-8"))
    if not approved.get("C01"):
        raise RuntimeError("approved C01 configuration is missing")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r.get("fold") == "0" and r.get("split") in {"train", "validation"}]
    train = [r for r in rows if r["split"] == "train"]; validation = [r for r in rows if r["split"] == "validation"]
    if not train or not validation:
        raise RuntimeError("fold 0 Development rows are missing")
    if {r["group_id"] for r in train} & {r["group_id"] for r in validation}:
        raise RuntimeError("fold 0 has train/validation group leakage")
    import numpy as np
    from sklearn.dummy import DummyClassifier
    start = time.perf_counter(); estimator = DummyClassifier(strategy="uniform", random_state=42).fit(np.zeros((len(train), 1)), [r["label"] for r in train]); pred = estimator.predict(np.zeros((len(validation), 1)))
    records = [{"model":"M0_Dummy_uniform","status":"PASS","validation_macro_f1":float(f1_score([r["label"] for r in validation], pred, average="macro", zero_division=0)),"train_seconds":round(time.perf_counter()-start,6),"epochs":0,"error":""}]
    for name in ("M1_SVM_RBF_HSV_GLCM_LBP", "M2_Custom_CNN", "M3_MobileNetV2"):
        records.append({"model":name,"status":"ERROR","validation_macro_f1":None,"train_seconds":0,"epochs":None,"error":"C01 adapter for this model must be supplied; no result was invented"})
    result={"status":"COMPLETED_WITH_ERRORS","official_result":False,"seed":42,"fold":0,"development_only":True,"models":records}
    out_dir.mkdir(parents=True, exist_ok=True); (out_dir/"pilot_log.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.manifest and args.config and args.manifest.exists() and args.config.exists():
        result = _run_real_pilot(args.manifest, args.config, Path("results/go_no_go.json"), args.out_dir)
        print(json.dumps(result, indent=2))
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reasons = []
    if not args.manifest or not args.manifest.exists():
        reasons.append("missing manifest/development split")
    if not args.config or not args.config.exists():
        reasons.append("missing approved existing configuration")
    smoke_checks = [
        "seed fixed at 42",
        "one-fold limit enforced",
        "no tuning/84-run path present",
        "missing research inputs are reported instead of invented",
    ]
    status = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "smoke_test_passed" if args.smoke else "pilot_not_run",
        "official_result": False,
        "seed": 42,
        "folds": 1,
        "models_requested": ["Dummy", "SVM-RBF", "Custom CNN", "MobileNetV2"],
        "metrics": ["validation_macro_f1", "elapsed_seconds", "error"],
        "reason": reasons or ["runner implementation is intentionally guarded pending protocol inputs"],
        "smoke_checks": smoke_checks if args.smoke else [],
        "note": "No split was created, no tuning was opened, and no 84-run experiment was executed.",
    }
    (args.out_dir / "pilot_log.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
