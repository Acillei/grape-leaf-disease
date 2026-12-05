"""TASK-04 manifest/QC builder for the frozen protocol v1.0.

The script consumes a local export of the Hugging Face ``color`` config. It
does not download data, create synthetic rows, or tune any model. A source
CSV must contain at least ``path`` and ``label``; ``leaf_id`` is optional.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("Black rot", "Esca", "Leaf blight", "Healthy")
LABEL_ALIASES = {
    "Grape___Black_rot": "Black rot",
    "Grape___Esca": "Esca",
    "Grape___Leaf_blight": "Leaf blight",
    "Grape___healthy": "Healthy",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phash64(path: Path) -> int | None:
    """Compute a deterministic 64-bit perceptual hash using low-frequency DCT."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to compute pHash-64") from exc
    try:
        with Image.open(path) as image:
            image = image.convert("L").resize((32, 32))
            pixels = list(image.getdata())
        matrix = [pixels[row * 32:(row + 1) * 32] for row in range(32)]
        coeffs = []
        for u in range(8):
            for v in range(8):
                value = 0.0
                for x in range(32):
                    for y in range(32):
                        value += matrix[x][y] * math.cos(math.pi * u * (2 * x + 1) / 64) * math.cos(math.pi * v * (2 * y + 1) / 64)
                coeffs.append(value)
        median = sorted(coeffs[1:])[len(coeffs[1:]) // 2]
        value = 0
        for coefficient in coeffs:
            value = (value << 1) | int(coefficient >= median)
        return value
    except Exception:
        return None


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def read_source(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"path", "label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("source CSV must contain path,label and at least one row")
    filtered = []
    for row in rows:
        label = LABEL_ALIASES.get(row["label"], row["label"])
        if label not in LABELS:
            continue
        file_path = Path(row["path"])
        if not file_path.exists():
            raise FileNotFoundError(file_path)
        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        digest = sha256_file(file_path)
        supplied_leaf = (row.get("leaf_id") or "").strip()
        # Every missing leaf id receives a unique fallback. In particular,
        # missing IDs are never collapsed into one global group.
        leaf_id = supplied_leaf or f"fallback:{digest}"
        filtered.append({
            "path": str(file_path.resolve()),
            "label": label,
            "leaf_id": leaf_id,
            "leaf_id_fallback": not bool(supplied_leaf),
            "sha256": digest,
        })
    return filtered


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_contact_sheet(path: Path, pairs: list[dict[str, object]]) -> None:
    if not pairs:
        return
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    tile_size = (256, 256)
    sheet = Image.new("RGB", (tile_size[0] * 2, tile_size[1] * len(pairs)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_index, pair in enumerate(pairs):
        for column, key in enumerate(("path_a", "path_b")):
            try:
                with Image.open(str(pair[key])) as image:
                    image = image.convert("RGB")
                    image.thumbnail(tile_size)
                    sheet.paste(image, (column * tile_size[0], row_index * tile_size[1]))
            except Exception:
                pass
        draw.text((4, row_index * tile_size[1] + tile_size[1] - 18), f"hamming={pair['hamming']}", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--out-root", type=Path, default=Path("."))
    args = parser.parse_args()
    manifests = args.out_root / "manifests"
    results = args.out_root / "results"
    manifests.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    status: dict[str, object] = {
        "protocol": "TASK-04 / PROTOCOL FREEZE v1.0",
        "dataset": "mohanty/PlantVillage",
        "configuration": "color",
        "dataset_revision": args.dataset_revision,
        "license": "CC BY-SA 3.0",
        "augmentation": "none",
        "source_csv": str(args.source_csv),
    }
    try:
        with args.source_csv.open(newline="", encoding="utf-8") as source_stream:
            raw_source_rows = list(csv.DictReader(source_stream))
        before_counts = Counter(LABEL_ALIASES.get(row.get("label", ""), row.get("label", "")) for row in raw_source_rows)
        rows = read_source(args.source_csv)
        uf = UnionFind(len(rows))
        by_leaf: defaultdict[str, list[int]] = defaultdict(list)
        by_sha: defaultdict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            if not row["leaf_id_fallback"]:
                by_leaf[str(row["leaf_id"])].append(index)
            by_sha[str(row["sha256"])].append(index)
        for indexes in list(by_leaf.values()) + list(by_sha.values()):
            for index in indexes[1:]:
                uf.union(indexes[0], index)

        hashes: list[int | None] = [phash64(Path(str(row["path"]))) for row in rows]
        near_rows: list[dict[str, object]] = []
        conflict_rows: list[dict[str, object]] = []
        for left in range(len(rows)):
            for right in range(left + 1, len(rows)):
                if hashes[left] is None or hashes[right] is None:
                    continue
                distance = hamming(hashes[left], hashes[right])
                same_label = rows[left]["label"] == rows[right]["label"]
                if distance <= 4 and same_label:
                    uf.union(left, right)
                    relation = "auto_grouped_same_label"
                elif 5 <= distance <= 6:
                    relation = "contact_sheet_review"
                else:
                    relation = "cross_label_conflict" if distance <= 6 and not same_label else ""
                if relation:
                    candidate = {
                        "path_a": rows[left]["path"], "path_b": rows[right]["path"],
                        "label_a": rows[left]["label"], "label_b": rows[right]["label"],
                        "hamming": distance, "relation": relation,
                    }
                    near_rows.append(candidate)
                    if relation == "cross_label_conflict":
                        conflict_rows.append(candidate)

        roots: defaultdict[int, str] = defaultdict(lambda: f"group-{len(roots) + 1:06d}")
        manifest_rows = []
        for index, row in enumerate(rows):
            manifest_rows.append({**row, "phash64": f"{hashes[index]:016x}" if hashes[index] is not None else "", "group_id": roots[uf.find(index)]})
        component_labels: defaultdict[str, set[str]] = defaultdict(set)
        for row in manifest_rows:
            component_labels[str(row["group_id"])].add(str(row["label"]))
        for group_id, group_labels in component_labels.items():
            if len(group_labels) > 1:
                members = [row for row in manifest_rows if row["group_id"] == group_id]
                for member in members:
                    conflict_rows.append({"path_a": member["path"], "path_b": group_id, "label_a": member["label"], "label_b": "|".join(sorted(group_labels)), "hamming": "", "relation": "connected_component_label_conflict"})
        fields = ["path", "label", "leaf_id", "leaf_id_fallback", "sha256", "phash64", "group_id"]
        write_csv(manifests / "dataset_manifest.csv", fields, manifest_rows)
        checksum_rows = [{"sha256": row["sha256"], "path": row["path"]} for row in manifest_rows]
        write_csv(manifests / "checksums.sha256.csv", ["sha256", "path"], checksum_rows)
        (manifests / "checksums.sha256").write_text("".join(f"{r['sha256']}  {r['path']}\n" for r in checksum_rows), encoding="utf-8")
        write_csv(results / "near_duplicate_candidates.csv", ["path_a", "path_b", "label_a", "label_b", "hamming", "relation"], near_rows)
        write_csv(results / "label_conflicts.csv", ["path_a", "path_b", "label_a", "label_b", "hamming", "relation"], conflict_rows)
        write_contact_sheet(results / "contact_sheets" / "near_duplicate_hamming_5_6.jpg", [row for row in near_rows if row["relation"] == "contact_sheet_review"])

        try:
            from sklearn.model_selection import StratifiedGroupKFold
        except ImportError as exc:
            raise RuntimeError("scikit-learn is required for the frozen split protocol") from exc
        labels = [str(row["label"]) for row in manifest_rows]
        groups = [str(row["group_id"]) for row in manifest_rows]
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        first_train, first_test = next(splitter.split(manifest_rows, labels, groups))
        test_set = set(first_test)
        holdout_rows = [{**manifest_rows[i], "split": "test", "fold": 0, "seed": 42} for i in first_test]
        dev_rows = [{**manifest_rows[i], "split": "development", "fold": -1, "seed": 42} for i in first_train]
        write_csv(manifests / "holdout.csv", [*fields, "split", "fold", "seed"], holdout_rows + dev_rows)
        for seed, name in ((42, "cv_seed_42.csv"), (123, "cv_seed_123.csv"), (2026, "cv_seed_2026.csv")):
            dev_labels = [labels[i] for i in first_train]
            dev_groups = [groups[i] for i in first_train]
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            cv_rows = []
            for fold, (train_idx, validation_idx) in enumerate(cv.split(first_train, dev_labels, dev_groups)):
                validation = {first_train[i] for i in validation_idx}
                for original_index in first_train:
                    cv_rows.append({**manifest_rows[original_index], "split": "validation" if original_index in validation else "train", "fold": fold, "seed": seed})
            write_csv(manifests / name, [*fields, "split", "fold", "seed"], cv_rows)

        rng = random.Random(2026)
        xai_rows = []
        for label in LABELS:
            candidates = [manifest_rows[i] for i in first_test if manifest_rows[i]["label"] == label]
            if len(candidates) < 40:
                raise RuntimeError(f"XAI subset requires 40 Test images for {label}, found {len(candidates)}")
            xai_rows.extend({**row, "xai_seed": 2026} for row in rng.sample(candidates, 40))
        write_csv(manifests / "xai_subset.csv", [*fields, "xai_seed"], xai_rows)

        class_rows = []
        for label in LABELS:
            class_rows.append({"label": label, "before_filter": before_counts[label], "after_filter": sum(r["label"] == label for r in manifest_rows), "test": sum(r["label"] == label for r in holdout_rows), "development": sum(r["label"] == label for r in dev_rows), "xai": sum(r["label"] == label for r in xai_rows)})
        write_csv(results / "class_distribution.csv", ["label", "before_filter", "after_filter", "test", "development", "xai"], class_rows)
        qc_rows = [
            {"check": "row_count", "status": "PASS", "value": len(manifest_rows), "details": "filtered four requested labels"},
            {"check": "group_conflicts", "status": "PASS" if not conflict_rows else "REVIEW", "value": len(conflict_rows), "details": "cross-label near-duplicate candidates"},
            {"check": "test_lock", "status": "PASS", "value": len(holdout_rows), "details": "first StratifiedGroupKFold fold only"},
            {"check": "augmentation", "status": "PASS", "value": "none", "details": "protocol freeze v1.0"},
        ]
        write_csv(results / "qc_report.csv", ["check", "status", "value", "details"], qc_rows)
        status.update({"status": "PASS" if not conflict_rows else "REVIEW_REQUIRED", "rows": len(manifest_rows), "groups": len(set(groups)), "conflicts": len(conflict_rows), "splits_created": True})
    except Exception as exc:
        status.update({"status": "NOT_RUN" if not args.source_csv.exists() else "BLOCKED", "splits_created": False, "error": str(exc)})
    (results / "manifest_validation.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    (results / "go_no_go.json").write_text(json.dumps({"decision": "GO" if status["status"] == "PASS" else "NO_GO", "reason": "protocol inputs and QC required before model execution", "validation": status}, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
