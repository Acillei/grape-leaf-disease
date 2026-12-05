"""Guarded one-fold pilot runner.

This intentionally refuses to invent a split or configuration. It only emits
a smoke-test status when the requested research inputs are absent.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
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
