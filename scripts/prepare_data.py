"""Prepare a provenance-aware PlantVillage grape manifest.

This module does not split data. It only filters the four requested classes,
hashes files, creates conservative groups, and reports counts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = {
    "Grape___Black_rot": "Black rot",
    "Grape___Esca": "Esca",
    "Grape___Leaf_blight": "Leaf blight",
    "Grape___healthy": "Healthy",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_fingerprint(path: Path) -> bytes | None:
    """Return an average-hash fingerprint when Pillow is available.

    Failure to decode is recorded as unavailable; the file is never removed.
    """
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as image:
            image = image.convert("L").resize((8, 8))
            pixels = list(image.getdata())
        mean = sum(pixels) / len(pixels)
        return bytes(int(pixel >= mean) for pixel in pixels)
    except Exception:
        return None


def hamming(left: bytes, right: bytes) -> int:
    return sum(a != b for a, b in zip(left, right))


def build_rows(dataset_root: Path) -> tuple[list[dict[str, object]], Counter, Counter]:
    before = Counter()
    after = Counter()
    candidates: list[tuple[Path, str, str]] = []
    for class_dir_name, label in LABELS.items():
        class_dir = dataset_root / class_dir_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                before[label] += 1
                candidates.append((path, label, class_dir_name))

    hashes = {path: sha256_file(path) for path, _, _ in candidates}
    exact_groups: defaultdict[str, list[Path]] = defaultdict(list)
    for path, digest in hashes.items():
        exact_groups[digest].append(path)

    fingerprints = {path: perceptual_fingerprint(path) for path, _, _ in candidates}
    rows = []
    for path, label, class_dir_name in candidates:
        # No leaf metadata exists in the raw PlantVillage color tree. The
        # relative parent path is retained as a transparent fallback only.
        leaf_id = f"fallback:{class_dir_name}/{path.stem}"
        digest = hashes[path]
        near = False
        fingerprint = fingerprints[path]
        if fingerprint is not None:
            near = any(
                other != path
                and fingerprints[other] is not None
                and hamming(fingerprint, fingerprints[other]) <= 4
                for other, _, _ in candidates
            )
        group_id = f"sha256:{digest}"
        rows.append(
            {
                "path": str(path.resolve()),
                "label": label,
                "leaf_id": leaf_id,
                "leaf_id_fallback": True,
                "sha256": digest,
                "group_id": group_id,
                "near_duplicate_candidate": near,
            }
        )
        after[label] += 1
    return rows, before, after


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.dataset_root.exists():
        raise SystemExit(f"Dataset root does not exist: {args.dataset_root}")
    rows, before, after = build_rows(args.dataset_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["path", "label", "leaf_id", "leaf_id_fallback", "sha256", "group_id", "near_duplicate_candidate"]
    with (args.out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        "before_filter": dict(sorted(before.items())),
        "after_filter": dict(sorted(after.items())),
        "total_before_filter": sum(before.values()),
        "total_after_filter": sum(after.values()),
    }
    (args.out_dir / "class_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    provenance = {
        "dataset": "PlantVillage",
        "source": "https://github.com/spMohanty/PlantVillage-Dataset",
        "variant": "color",
        "dataset_version": args.dataset_version,
        "license": "CC BY-SA 3.0 (verify against downloaded snapshot)",
        "labels_kept": list(LABELS.values()),
        "split_status": "not created; test set remains locked",
        "leaf_id_status": "fallback derived from class directory and filename; manual review required",
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
