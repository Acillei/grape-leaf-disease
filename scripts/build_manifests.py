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
import random
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("Black rot", "Esca", "Leaf blight", "Healthy")
def normalize_label(value: object) -> str:
    """Normalize Hugging Face ClassLabel names to the frozen four-class schema."""
    text = " ".join(str(value).replace("_", " ").split()).strip().casefold()
    aliases = {
        "grape black rot": "Black rot",
        "grape black rot disease": "Black rot",
        "black rot": "Black rot",
        "grape esca": "Esca",
        "grape esca (black measles)": "Esca",
        "grape esca black measles": "Esca",
        "grape black measles": "Esca",
        "esca": "Esca",
        "black measles": "Esca",
        "grape leaf blight": "Leaf blight",
        "grape leaf blight (isariopsis leaf spot)": "Leaf blight",
        "grape leaf blight isariopsis leaf spot": "Leaf blight",
        "grape isariopsis leaf spot": "Leaf blight",
        "leaf blight": "Leaf blight",
        "isariopsis leaf spot": "Leaf blight",
        "grape healthy": "Healthy",
        "grape healthy leaf": "Healthy",
        "healthy": "Healthy",
    }
    return aliases.get(text, str(value).strip())


LABEL_ALIASES = {
    "Grape___Black_rot": "Black rot",
    "Grape___Esca": "Esca",
    "Grape___Leaf_blight": "Leaf blight",
    "Grape___healthy": "Healthy",
    "Black Rot": "Black rot",
    "Black rot": "Black rot",
    "Black Measles": "Esca",
    "Esca (Black Measles)": "Esca",
    "Leaf Blight": "Leaf blight",
    "Leaf Blight (Isariopsis Leaf Spot)": "Leaf blight",
    "Isariopsis Leaf Spot": "Leaf blight",
    "Healthy": "Healthy",
}


def canonical_label(value: object) -> str:
    return LABEL_ALIASES.get(str(value).strip(), normalize_label(value))


def is_unverified_leaf_id(value: object) -> bool:
    text = str(value or "").strip().casefold()
    return not text or text.startswith("fallback_") or text.startswith("fallback:")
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
        import numpy as np
        from scipy.fft import dctn
    except ImportError as exc:
        raise RuntimeError("Pillow is required to compute pHash-64") from exc
    try:
        with Image.open(path) as image:
            image = image.convert("L").resize((32, 32))
            pixels = list(image.getdata())
        coefficients = dctn(np.asarray(pixels, dtype=np.float64).reshape(32, 32), type=2, norm="ortho")[:8, :8].reshape(-1)
        median = float(np.median(coefficients[1:]))
        value = 0
        for coefficient in coefficients:
            value = (value << 1) | int(coefficient >= median)
        return value
    except Exception:
        return None


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def read_review_decisions(path: Path | None) -> dict[tuple[str, str], str]:
    if path is None or not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        decisions = {}
        for row in csv.DictReader(stream):
            left, right = sorted((str(Path(row["path_a"]).resolve()), str(Path(row["path_b"]).resolve())))
            decision = row["decision"].strip().lower()
            if decision not in {"merge", "separate", "conflict_resolved"}:
                raise ValueError(f"Unsupported review decision: {decision}")
            decisions[(left, right)] = decision
        return decisions


def read_source(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"path", "label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("source CSV must contain path,label and at least one row")
    filtered = []
    for row in rows:
        label = canonical_label(row["label"])
        if label not in LABELS:
            continue
        file_path = Path(row["path"])
        if not file_path.exists():
            raise FileNotFoundError(file_path)
        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        digest = sha256_file(file_path)
        try:
            from PIL import Image
            with Image.open(file_path) as image:
                image_width, image_height = image.size
                image.verify()
            image_corrupt = False
        except Exception:
            image_width, image_height, image_corrupt = 0, 0, True
        supplied_leaf = (row.get("leaf_id") or "").strip()
        # Every missing leaf id receives a unique fallback. In particular,
        # missing IDs are never collapsed into one global group.
        leaf_id_fallback = is_unverified_leaf_id(supplied_leaf)
        leaf_id = supplied_leaf if supplied_leaf and not leaf_id_fallback else f"fallback:{digest}"
        filtered.append({
            "path": str(file_path.resolve()),
            "label": label,
            "leaf_id": leaf_id,
            "leaf_id_fallback": leaf_id_fallback,
            "sha256": digest,
            "image_id": f"img-{hashlib.sha1(str(file_path.resolve()).encode('utf-8')).hexdigest()[:16]}",
            "image_width": image_width,
            "image_height": image_height,
            "image_corrupt": image_corrupt,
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
    page_size = 50
    path.parent.mkdir(parents=True, exist_ok=True)
    for page_index in range(0, len(pairs), page_size):
        page_pairs = pairs[page_index:page_index + page_size]
        sheet = Image.new("RGB", (tile_size[0] * 2, tile_size[1] * len(page_pairs)), "white")
        draw = ImageDraw.Draw(sheet)
        for row_index, pair in enumerate(page_pairs):
            for column, key in enumerate(("path_a", "path_b")):
                try:
                    with Image.open(str(pair[key])) as image:
                        image = image.convert("RGB")
                        image.thumbnail(tile_size)
                        sheet.paste(image, (column * tile_size[0], row_index * tile_size[1]))
                except Exception:
                    pass
            draw.rectangle((0, row_index * tile_size[1] + 238, 512, row_index * tile_size[1] + 256), fill="white")
            draw.text((4, row_index * tile_size[1] + 240), f"#{page_index+row_index+1} {pair.get('label_a', '')} / {pair.get('label_b', '')} h={pair.get('hamming', '')}", fill="black")
        suffix = "" if page_index == 0 else f"_page_{page_index // page_size + 1:03d}"
        sheet.save(path.with_name(path.stem + suffix + path.suffix))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--out-root", type=Path, default=Path("."))
    parser.add_argument("--review-csv", type=Path, help="CSV with path_a,path_b,decision from visual review")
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
        # Invalidate old final outputs before a new QC attempt.
        (results / "go_no_go.json").write_text(json.dumps({"decision":"NO_GO", "reason":"QC running"}))
        for name in ("holdout.csv", "cv_seed_42.csv", "cv_seed_123.csv", "cv_seed_2026.csv", "xai_subset.csv", "checksums.sha256"):
            (manifests / name).unlink(missing_ok=True)
        with args.source_csv.open(newline="", encoding="utf-8") as source_stream:
            raw_source_rows = list(csv.DictReader(source_stream))
        before_counts = Counter(canonical_label(row.get("label", "")) for row in raw_source_rows)
        rows = read_source(args.source_csv)
        present_labels = {str(row["label"]) for row in rows}
        missing_labels = [label for label in LABELS if label not in present_labels]
        if missing_labels:
            raise RuntimeError(
                "Missing required class(es) after filtering: " + ", ".join(missing_labels)
            )
        review_decisions = read_review_decisions(args.review_csv)
        corrupted = [row for row in rows if row["image_corrupt"]]
        if corrupted:
            raise RuntimeError(f"Corrupted images detected: {len(corrupted)}")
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
        if any(h is None for h in hashes):
            raise RuntimeError("pHash failed for one or more images")
        near_rows: list[dict[str, object]] = []
        conflict_rows: list[dict[str, object]] = []
        for left in range(len(rows)):
            for right in range(left + 1, len(rows)):
                if hashes[left] is None or hashes[right] is None:
                    continue
                distance = hamming(hashes[left], hashes[right])
                same_label = rows[left]["label"] == rows[right]["label"]
                review_key = tuple(sorted((str(rows[left]["path"]), str(rows[right]["path"]))))
                decision = review_decisions.get(review_key)
                if distance <= 4 and same_label:
                    uf.union(left, right)
                    relation = "auto_grouped_same_label"
                elif not same_label and distance <= 6:
                    relation = "review_conflict_resolved" if decision == "conflict_resolved" else "cross_label_conflict"
                elif 5 <= distance <= 6:
                    if decision == "merge":
                        uf.union(left, right)
                        relation = "review_merged"
                    elif decision == "separate":
                        relation = "review_separate"
                    else:
                        relation = "contact_sheet_review"
                else:
                    relation = "cross_label_conflict" if distance <= 6 and not same_label and decision != "conflict_resolved" else ""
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
                unresolved_component = any(
                    left["label"] != right["label"]
                    and review_decisions.get(tuple(sorted((str(left["path"]), str(right["path"]))))) != "conflict_resolved"
                    for position, left in enumerate(members)
                    for right in members[position + 1:]
                )
                if unresolved_component:
                    for position, left in enumerate(members):
                        for right in members[position + 1:]:
                            if left["label"] != right["label"] and review_decisions.get(tuple(sorted((str(left["path"]), str(right["path"]))))) != "conflict_resolved":
                                conflict_rows.append({"path_a": left["path"], "path_b": right["path"], "label_a": left["label"], "label_b": right["label"], "hamming": "", "relation": "connected_component_label_conflict"})
        fields = ["path", "image_id", "label", "leaf_id", "leaf_id_fallback", "sha256", "phash64", "image_width", "image_height", "image_corrupt", "group_id"]
        write_csv(manifests / "dataset_manifest.csv", fields, manifest_rows)
        checksum_rows = [{"sha256": row["sha256"], "path": row["path"]} for row in manifest_rows]
        write_csv(manifests / "checksums.sha256.csv", ["sha256", "path"], checksum_rows)
        (manifests / "checksums.sha256").write_text("".join(f"{r['sha256']}  {r['path']}\n" for r in checksum_rows), encoding="utf-8")
        write_csv(results / "near_duplicate_candidates.csv", ["path_a", "path_b", "label_a", "label_b", "hamming", "relation"], near_rows)
        write_csv(results / "label_conflicts.csv", ["path_a", "path_b", "label_a", "label_b", "hamming", "relation"], conflict_rows)
        write_contact_sheet(results / "contact_sheets" / "near_duplicate_hamming_5_6.jpg", [row for row in near_rows if row["relation"] == "contact_sheet_review"])

        pending = [r for r in near_rows if r["relation"] == "contact_sheet_review"]
        write_contact_sheet(results / "contact_sheets" / "label_conflicts.jpg", conflict_rows)
        review_template = list({(r["path_a"], r["path_b"]): r for r in pending + conflict_rows}.values())
        write_csv(results / "review_template.csv", ["path_a", "path_b", "decision"], [{"path_a": r["path_a"], "path_b": r["path_b"], "decision": ""} for r in review_template])
        if pending or conflict_rows:
            raise RuntimeError(f"Visual review required: {len(pending)} pending pairs, {len(conflict_rows)} conflicts; no final split authorized")
        if len({r["image_id"] for r in manifest_rows}) != len(manifest_rows):
            raise RuntimeError("Duplicate image IDs")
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
        fold_checks = []
        for seed, name in ((42, "cv_seed_42.csv"), (123, "cv_seed_123.csv"), (2026, "cv_seed_2026.csv")):
            dev_labels = [labels[i] for i in first_train]
            dev_groups = [groups[i] for i in first_train]
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            cv_rows = []
            validation_counts = Counter()
            for fold, (train_idx, validation_idx) in enumerate(cv.split(first_train, dev_labels, dev_groups)):
                validation = {first_train[i] for i in validation_idx}
                validation_counts.update(validation)
                if set(dev_labels[i] for i in train_idx) != set(LABELS) or set(dev_labels[i] for i in validation_idx) != set(LABELS):
                    raise RuntimeError(f"Missing class in CV seed {seed} fold {fold}")
                train_groups = {groups[first_train[i]] for i in train_idx}
                validation_groups = {groups[first_train[i]] for i in validation_idx}
                fold_checks.append({"check": f"cv_seed_{seed}_fold_{fold}", "status": "PASS" if not (train_groups & validation_groups) else "FAIL", "value": len(train_groups & validation_groups), "details": "train/validation group intersection"})
                for original_index in first_train:
                    cv_rows.append({**manifest_rows[original_index], "split": "validation" if original_index in validation else "train", "fold": fold, "seed": seed})
            if validation_counts != Counter({i: 1 for i in first_train}):
                raise RuntimeError(f"Invalid validation coverage for seed {seed}")
            write_csv(manifests / name, [*fields, "split", "fold", "seed"], cv_rows)

        rng = random.Random(2026)
        xai_rows = []
        for label in LABELS:
            candidates = [manifest_rows[i] for i in first_test if manifest_rows[i]["label"] == label]
            if len(candidates) < 40:
                raise RuntimeError(f"XAI subset requires 40 Test images for {label}, found {len(candidates)}")
            xai_rows.extend({**row, "xai_seed": 2026} for row in rng.sample(candidates, 40))
        write_csv(manifests / "xai_subset.csv", [*fields, "xai_seed"], xai_rows)
        manifest_files = [manifests / name for name in ("dataset_manifest.csv", "holdout.csv", "cv_seed_42.csv", "cv_seed_123.csv", "cv_seed_2026.csv", "xai_subset.csv")]
        manifest_checksum_lines = [f"{sha256_file(file)}  {file.name}" for file in manifest_files]
        (manifests / "checksums.sha256").write_text("\n".join(manifest_checksum_lines) + "\n", encoding="utf-8")

        class_rows = []
        for label in LABELS:
            class_rows.append({"label": label, "before_filter": before_counts[label], "after_filter": sum(r["label"] == label for r in manifest_rows), "test": sum(r["label"] == label and r["split"] == "test" for r in holdout_rows), "development": sum(r["label"] == label and r["split"] == "development" for r in dev_rows), "xai": sum(r["label"] == label for r in xai_rows)})
        write_csv(results / "class_distribution.csv", ["label", "before_filter", "after_filter", "test", "development", "xai"], class_rows)
        test_rows = [manifest_rows[i] for i in first_test]
        development_rows = [manifest_rows[i] for i in first_train]
        test_ids, development_ids = {r["image_id"] for r in test_rows}, {r["image_id"] for r in development_rows}
        test_groups, development_groups = {r["group_id"] for r in test_rows}, {r["group_id"] for r in development_rows}
        test_sha, development_sha = {r["sha256"] for r in test_rows}, {r["sha256"] for r in development_rows}
        qc_rows = [
            {"check": "row_count", "status": "PASS", "value": len(manifest_rows), "details": "filtered four requested labels"},
            {"check": "corrupted_images", "status": "PASS", "value": sum(r["image_corrupt"] for r in manifest_rows), "details": "all images decoded and verified"},
            {"check": "image_id_uniqueness", "status": "PASS" if len({r["image_id"] for r in manifest_rows}) == len(manifest_rows) else "REVIEW", "value": len(manifest_rows) - len({r["image_id"] for r in manifest_rows}), "details": "duplicate image IDs"},
            {"check": "group_conflicts", "status": "PASS" if not conflict_rows else "REVIEW", "value": len(conflict_rows), "details": "cross-label near-duplicate candidates"},
            {"check": "test_lock", "status": "PASS", "value": len(holdout_rows), "details": "first StratifiedGroupKFold fold only"},
            {"check": "test_development_image_id_intersection", "status": "PASS" if not (test_ids & development_ids) else "FAIL", "value": len(test_ids & development_ids), "details": "image ID leakage"},
            {"check": "test_development_group_intersection", "status": "PASS" if not (test_groups & development_groups) else "FAIL", "value": len(test_groups & development_groups), "details": "group leakage"},
            {"check": "test_development_sha256_intersection", "status": "PASS" if not (test_sha & development_sha) else "FAIL", "value": len(test_sha & development_sha), "details": "exact duplicate leakage"},
            {"check": "augmentation", "status": "PASS", "value": "none", "details": "protocol freeze v1.0"},
        ]
        qc_rows.extend(fold_checks)
        write_csv(results / "qc_report.csv", ["check", "status", "value", "details"], qc_rows)
        card = args.out_root / "docs" / "data_card.md"
        card.parent.mkdir(parents=True, exist_ok=True)
        card.write_text("# Data Card — PlantVillage color\n\nSource: https://huggingface.co/datasets/mohanty/PlantVillage (CC BY-SA 3.0 as reported by source). Revision: " + args.dataset_revision + "\n\nFour grape classes; laboratory-style imagery, limited field generalization. No augmentation. Groups use verified leaf_id, SHA-256 and reviewed pHash. Missing leaf IDs do not establish same-leaf identity.\n\n|Class|Exported|QC valid|Development|Test|XAI|\n|---|---:|---:|---:|---:|---:|\n" + "".join(f"|{r['label']}|{r['before_filter']}|{r['after_filter']}|{r['development']}|{r['test']}|{r['xai']}|\n" for r in class_rows) + f"\nGroups: {len(set(groups))}; fallback images: {sum(r['leaf_id_fallback'] for r in manifest_rows)}. Development: {len(first_train)/len(rows):.2%}; Test: {len(first_test)/len(rows):.2%}. See QC and provenance files for details.\n", encoding="utf-8")
        status.update({"status": "PASS" if all(r["status"] == "PASS" for r in qc_rows) else "REVIEW_REQUIRED", "rows": len(manifest_rows), "groups": len(set(groups)), "near_duplicate_candidates": len(near_rows), "conflicts": len(conflict_rows), "splits_created": True})
    except Exception as exc:
        status.update({"status": "NOT_RUN" if not args.source_csv.exists() else "BLOCKED", "splits_created": False, "error": str(exc)})
        write_csv(results / "qc_report.csv", ["check", "status", "value", "details"], [{"check": "pipeline", "status": status["status"], "value": 0, "details": str(exc)}])
    (results / "source_provenance.json").write_text(json.dumps({"dataset": "mohanty/PlantVillage", "configuration": "color", "revision": args.dataset_revision, "license": "CC BY-SA 3.0", "source": "https://huggingface.co/datasets/mohanty/PlantVillage"}, indent=2), encoding="utf-8")
    (results / "manifest_validation.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    (results / "go_no_go.json").write_text(json.dumps({"decision": "GO" if status.get("status") == "PASS" else "NO_GO", "reason": "protocol inputs, visual review and QC are required before model execution", "validation": status}, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
