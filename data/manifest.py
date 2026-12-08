"""Read split manifests using either supported column convention."""

import csv
import json
from pathlib import Path

from engine.files import sha


CLASSES = dict(enumerate(("Band", "2 lobes", "3 lobes", "4 lobes", ">=5 lobes")))
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "lodinext.json"


def load_config(path=None):
    return json.loads((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


def read_manifest(path, data_root):
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        file_key, label_key = ("image_path", "target_index") if "image_path" in columns else ("filepath", "label")
        if not {"sample_id", file_key, label_key} <= columns:
            raise ValueError(f"Missing sample, path, or label column in {path}")
        for line, record in enumerate(reader, 2):
            sample_id = record["sample_id"]
            label = int(record[label_key])
            if not sample_id or sample_id in seen or label not in CLASSES:
                raise ValueError(f"Invalid sample ID or class at {path}:{line}")
            seen.add(sample_id)
            image = data_root / record[file_key]
            checksum = record.get("sha256", "").strip().lower()
            if not image.is_file():
                raise FileNotFoundError(image)
            if checksum and sha(image) != checksum:
                raise ValueError(f"Image checksum mismatch at {path}:{line}")
            rows.append(dict(sample_id=sample_id, filepath=str(image), label=label, sha256=checksum))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows
